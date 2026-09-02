"""Evaluation dataset backed by a fairchem ``.aselmdb`` database.

The counterpart of ``LMDBInMemoryDataset`` for materials data. Reads lazily
rather than materialising everything up front: MPTrj-scale sets do not fit
comfortably in memory, and the eval loop only makes a single pass.

Emits the same fields as the molecular path (``z``, ``pos``, ``id``, ``energy``,
``forces``) plus ``cell`` and ``pbc``, with ``cell`` shaped [1, 3, 3] so PyG
batching yields [batch_size, 3, 3]. When the database also stores a stress
tensor -- MPTrj does -- it is emitted as ``stress``, shaped [1, 9] so batching
yields [batch_size, 9], which is the shape EquiformerV3 predicts.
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
        load_stress: Optional[bool] = None,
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
        # Stress is optional: only the materials databases carry it, and only a
        # stress-regressing model has any use for it. Auto-detected from the
        # first row rather than configured, so that a database either yields the
        # field for every sample or for none -- a mix would not collate.
        self.load_stress = (
            self._probe_stress(probe) if load_stress is None else bool(load_stress)
        )
        self._release(probe)

    @staticmethod
    def _probe_stress(dataset) -> bool:
        """Whether the database stores a stress tensor, judged by its first row."""
        try:
            dataset.get_atoms(0).get_stress(voigt=False)
        except Exception:  # noqa: BLE001 - absent stress raises several types
            return False
        return True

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

        if self.load_stress:
            try:
                # voigt=False: the model predicts the full 3x3, flattened.
                # eV/Angstrom^3, and unscaled -- energy_scale/force_scale are
                # the molecular path's unit conversions and neither applies to
                # a stress, which is an energy density.
                # reshape, not view: ASE builds the 3x3 from the Voigt form,
                # which is not contiguous.
                stress = np.asarray(
                    atoms.get_stress(voigt=False), dtype=float
                ).reshape(9)
            except (RuntimeError, AttributeError) as err:
                raise ValueError(
                    f"Structure {idx} in {self.db_path} has no stress, but the "
                    "first row of the database does. Pass load_stress=False to "
                    "ignore stress entirely."
                ) from err
            data.stress = torch.tensor(stress, dtype=torch.float).view(1, 9)

        if self.transform is not None:
            data = self.transform(data)

        return data
