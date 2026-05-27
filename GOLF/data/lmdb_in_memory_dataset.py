import os
import lmdb
import orjson
import zlib
import numpy as np
import warnings
import torch
from torch_geometric.data import InMemoryDataset, Data
import time

from typing import List, Callable


class LMDBInMemoryDataset(InMemoryDataset):
    """An in-memory dataset that reads all entries from an LMDB database,
    converts them to PyG Data objects, and stores them for fast access.

    This design is inspired by the PyGNablaDFT dataset class.

    Args:
        db_path (str): Full path to the LMDB file.
        energy_scale (float): Factor to scale energies.
        force_scale (float): Factor to scale forces.
        transform (Callable, optional): A function/transform that takes in a Data object and returns a transformed version.
        pre_transform (Callable, optional): A function/transform that takes in a Data object and returns a transformed version.
    """

    # Suffix used for the raw LMDB file.
    db_suffix = ".lmdb"

    @property
    def raw_file_names(self) -> List[str]:
        # Return the basename of the LMDB file.
        return [os.path.basename(self.db_path)]

    @property
    def processed_file_names(self) -> str:
        # Construct a processed file name by removing the .db suffix (if present)
        # and appending "_processed.pt".
        base = os.path.basename(self.db_path)
        if base.endswith(self.db_suffix):
            base = base[: -len(self.db_suffix)]
        return f"{base}_processed.pt"

    def __init__(
        self,
        db_path: str,
        energy_scale: float = 1.0,
        force_scale: float = 1.0,
        transform: Callable = None,
        pre_transform: Callable = None,
    ):
        self.db_path = db_path
        self.energy_scale = energy_scale
        self.force_scale = force_scale

        # Prepare to hold processed data from one or more files.
        self.data_all = []
        self.slices_all = []
        self.offsets = [0]

        # The raw directory is the directory that contains the LMDB file.
        super(LMDBInMemoryDataset, self).__init__(
            os.path.dirname(db_path), transform, pre_transform
        )

        # Load all processed files.
        for path in self.processed_paths:
            data, slices = torch.load(path)
            self.data_all.append(data)
            self.slices_all.append(slices)
            # Use the first key in slices to determine the number of graphs.
            key = list(slices.keys())[0]
            self.offsets.append(len(slices[key]) - 1 + self.offsets[-1])

    def len(self) -> int:
        return sum(
            len(slices[list(slices.keys())[0]]) - 1 for slices in self.slices_all
        )

    def get(self, idx: int) -> Data:
        # Determine which processed chunk this index belongs to.
        data_idx = 0
        while data_idx < len(self.data_all) - 1 and idx >= self.offsets[data_idx + 1]:
            data_idx += 1
        # Set the current data and slices.
        self.data = self.data_all[data_idx]
        self.slices = self.slices_all[data_idx]
        # Adjust index relative to the offset.
        return super(LMDBInMemoryDataset, self).get(idx - self.offsets[data_idx])

    def download(self) -> None:
        # Implement download logic if needed.
        # For example, if the LMDB file should be downloaded from a remote source.
        pass

    def process(self) -> None:
        # Distributed-safe: ensure only one rank processes while others wait
        processed_file = self.processed_paths[0]
        lock_path = processed_file + ".lock"

        # Fast path: if another rank already processed
        if os.path.exists(processed_file):
            return

        # Try to acquire a simple file lock. If it exists, wait until processing is done.
        have_lock = False
        while not have_lock:
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                have_lock = True
            except FileExistsError:
                # Another process is processing. Wait until the lock is released
                # and the processed file exists (writer finished and moved file).
                if (not os.path.exists(lock_path)) and os.path.exists(processed_file):
                    return
                time.sleep(1.0)

        try:
            # Double-check in case another rank finished between acquiring the lock attempt loop
            if os.path.exists(processed_file):
                return

            env = lmdb.open(
                self.raw_paths[0],
                map_size=1 << 40,  # adjust map size as needed
                subdir=False,
                readonly=True,
                lock=False,
                meminit=False,
            )
            txn = env.begin(write=False)
            # Try to get the number of entries from the 'db_length' key.
            db_length_data = txn.get("db_length".encode("ascii"))
            if db_length_data is None:
                # Fall back to LMDB stats.
                db_len = env.stat()["entries"]
            else:
                db_len = orjson.loads(zlib.decompress(db_length_data))

            samples = []
            for idx in range(1, db_len + 1):
                raw_data = txn.get(f"{idx}".encode("ascii"))
                if raw_data is None:
                    warnings.warn(f"ID {idx} missing from the database!")
                    continue
                decoded = orjson.loads(zlib.decompress(raw_data))
                data_obj = Data(
                    z=torch.tensor(decoded["numbers"], dtype=torch.long),
                    pos=torch.tensor(decoded["positions"], dtype=torch.float),
                    id=torch.tensor([idx], dtype=torch.long),
                )
                energy = decoded["data"].get("energy") or decoded["data"].get(
                    "initial_energy"
                )
                if energy is not None:
                    if isinstance(energy, list):
                        energy_value = energy[0]
                    elif isinstance(energy, np.ndarray):
                        energy_value = energy.item()
                    else:
                        energy_value = energy
                    energy_value *= self.energy_scale
                else:
                    raise ValueError(
                        f"Energy for the molecule with ID {idx} is not present in the database!"
                    )
                data_obj.energy = torch.tensor([energy_value], dtype=torch.float)
                forces = decoded["data"].get("forces")
                if forces is not None:
                    forces = np.array(forces).reshape(-1, 3) * self.force_scale
                    data_obj.forces = torch.tensor(forces, dtype=torch.float)
                else:
                    raise ValueError(
                        f"Forces for the molecule with ID {idx} are not present in the database!"
                    )
                charges = decoded["data"].get("charges")
                if charges is not None:
                    data_obj.charges = torch.tensor(charges, dtype=torch.float)
                samples.append(data_obj)

            # Optionally filter or transform the samples.
            if self.pre_filter is not None:
                samples = [data for data in samples if self.pre_filter(data)]
            if self.pre_transform is not None:
                samples = [self.pre_transform(data) for data in samples]

            # Collate the list of Data objects into a single Data object and slices.
            data, slices = self.collate(samples)
            # Save the processed data.
            tmp_file = processed_file + ".tmp"
            torch.save((data, slices), tmp_file)
            # Atomic move to signal completeness to other ranks
            os.replace(tmp_file, processed_file)
            print(f"Saved processed dataset: {processed_file}")
        finally:
            # Release the lock
            try:
                if os.path.exists(lock_path):
                    os.remove(lock_path)
            except Exception:
                pass
