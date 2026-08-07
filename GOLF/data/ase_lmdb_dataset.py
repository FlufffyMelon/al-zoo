"""Evaluation dataset backed by a fairchem ``.aselmdb`` database.

The counterpart of ``LMDBInMemoryDataset`` for materials data. Reads lazily
rather than materialising everything up front: MPTrj-scale sets do not fit
comfortably in memory, and the eval loop only makes a single pass.

Emits the same fields as the molecular path (``z``, ``pos``, ``id``, ``energy``,
``forces``) plus ``cell`` and ``pbc``, with ``cell`` shaped [1, 3, 3] so PyG
batching yields [batch_size, 3, 3].
"""

import os
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from .element_references import reference_energy, resolve_element_references


class AseLmdbDataset(Dataset):
    def __init__(
        self,
        db_path: str,
        energy_scale: float = 1.0,
        force_scale: float = 1.0,
        transform: Optional[Callable] = None,
        element_references=None,
    ) -> None:
        self.db_path = db_path
        self.energy_scale = energy_scale
        self.force_scale = force_scale
        self.transform = transform
        # References are in eV like the raw labels, so they are subtracted
        # before energy_scale is applied (hence scale=1.0 here).
        self.element_references = resolve_element_references(element_references)

        self._dataset = None
        self._dataset_pid = None
        # Samplers ask for the length before any worker exists, so read it now
        # and immediately drop the handles again.
        probe = self._open()
        self._length = len(probe)
        self._release(probe)

    def _open(self):
        from fairchem.core.datasets import AseDBDataset

        return AseDBDataset({"src": self.db_path})

    @staticmethod
    def _release(dataset) -> None:
        for db in getattr(dataset, "dbs", []):
            try:
                db.close()
            except Exception:  # noqa: BLE001 - best effort; handles may be shared
                pass

    @property
    def dataset(self):
        """The AseDBDataset, opened once per process.

        An open LMDB Environment must not be carried across a fork: the child
        inherits the parent's mmap and lock-table slot and segfaults once both
        sides read. DataLoader workers fork by default, so the handles are
        created lazily and re-created whenever the pid changes. This also keeps
        the object picklable, which spawn/forkserver workers require.
        """
        pid = os.getpid()
        if self._dataset is None or self._dataset_pid != pid:
            self._dataset = self._open()
            self._dataset_pid = pid
        return self._dataset

    def __getstate__(self) -> dict:
        # Never ship live handles to another process.
        state = self.__dict__.copy()
        state["_dataset"] = None
        state["_dataset_pid"] = None
        return state

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Data:
        atoms = self.dataset.get_atoms(int(idx))

        data = Data(
            z=torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long),
            pos=torch.tensor(atoms.get_positions(), dtype=torch.float),
            id=torch.tensor([int(idx)], dtype=torch.long),
        )
        # See BasicEnv.reset_single_env for why natoms is set per-Data.
        data.natoms = torch.tensor([data.pos.shape[0]], dtype=torch.long)
        data.cell = torch.tensor(
            np.asarray(atoms.get_cell()), dtype=torch.float
        ).view(1, 3, 3)
        data.pbc = torch.tensor(np.asarray(atoms.get_pbc()), dtype=torch.bool).view(
            1, 3
        )

        try:
            energy = reference_energy(
                float(atoms.get_potential_energy()),
                atoms.get_atomic_numbers(),
                self.element_references,
            ) * self.energy_scale
            forces = np.asarray(atoms.get_forces(), dtype=float) * self.force_scale
        except (RuntimeError, AttributeError) as err:
            raise ValueError(
                f"Structure {idx} in {self.db_path} has no energy/forces attached."
            ) from err

        data.energy = torch.tensor([energy], dtype=torch.float)
        data.forces = torch.tensor(forces, dtype=torch.float)

        if self.transform is not None:
            data = self.transform(data)

        return data
