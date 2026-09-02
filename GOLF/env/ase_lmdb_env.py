"""Environment backed by a fairchem ``.aselmdb`` database (materials data).

``BasicEnv`` reads a raw LMDB whose values are zlib-compressed orjson blobs keyed
by ``"{idx}"`` — the format the molecular GOLF datasets use. Materials datasets
such as MPTrj ship as a directory of ``.aselmdb`` files in fairchem's
``AseDBDataset`` format, which is an ASE database and completely different on
disk. Rather than convert the dataset offline, this module swaps out the three
storage-facing methods (``_open_db``, ``get_db_length``, ``get_molecule``) and
leaves the rest of the env machinery untouched.

``get_molecule`` returns the same dict shape ``reset_single_env`` already expects,
plus ``cell`` and ``pbc``.

Units: eV and eV/A, unconverted. MPTrj labels are native VASP eV and
``vasp_worker.py`` returns eV, so the materials pipeline is eV end to end and
``energy_scale``/``force_scale`` stay at 1.0. (The molecular pipeline and its
psi4 worker are Hartree end to end; the two never mix within one run.)
"""

import os
from typing import Optional

import numpy as np

from GOLF.data.element_references import reference_energy, resolve_element_references

from .basic_env import BasicEnv
from .optimization_wrapper import OptimizationWrapper


class AseLmdbMixin:
    """Storage backend for fairchem ``AseDBDataset`` sources."""

    def __init__(self, *args, element_references=None, **kwargs):
        # Resolved before super().__init__, which calls _open_db().
        # Must match what the pretraining dataset and the DFT oracle subtract,
        # or the model trains against a shifting energy target.
        self.element_references = resolve_element_references(element_references)
        super().__init__(*args, **kwargs)

    def _open_db(self) -> None:
        self._dataset = None
        self._dataset_pid = None
        # BasicEnv.close()/__del__ paths poke at these; keep them defined.
        self.env = None
        self.txn = None
        probe = self._open()
        self._length = len(probe)
        self._release(probe)

    def _open(self):
        # Imported lazily: only materials runs need fairchem installed.
        from fairchem.core.datasets import AseDBDataset

        return AseDBDataset({"src": self.db_path})

    @staticmethod
    def _release(dataset) -> None:
        for db in getattr(dataset, "dbs", []):
            try:
                db.close()
            except Exception:  # noqa: BLE001 - best effort
                pass

    @property
    def dataset(self):
        """Opened once per process; see AseLmdbDataset.dataset for why."""
        pid = os.getpid()
        if self._dataset is None or self._dataset_pid != pid:
            self._dataset = self._open()
            self._dataset_pid = pid
        return self._dataset

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_dataset"] = None
        state["_dataset_pid"] = None
        return state

    def get_db_length(self) -> int:
        return self._length

    def get_molecule(self, idx: int) -> Optional[dict]:
        """Return one structure in the dict shape ``reset_single_env`` expects.

        ``BasicEnv.initial_conformations_ids`` is 1-based (``arange(1, len + 1)``)
        while ``AseDBDataset`` is 0-based, hence the shift.
        """
        dataset_idx = int(idx) - 1
        if dataset_idx < 0 or dataset_idx >= len(self.dataset):
            return None

        atoms = self.dataset.get_atoms(dataset_idx)

        try:
            energy = float(atoms.get_potential_energy())
            forces = np.asarray(atoms.get_forces(), dtype=float)
        except (RuntimeError, AttributeError) as err:
            raise ValueError(
                f"Structure {idx} in {self.db_path} has no energy/forces attached. "
                "The aselmdb must store labels for GOLF to train against."
            ) from err

        numbers = atoms.get_atomic_numbers()
        # In eV here; BasicEnv applies energy_scale afterwards.
        energy = reference_energy(energy, numbers, self.element_references)

        data = {"energy": energy, "forces": forces.tolist()}

        # The energy of this frame's relaxed structure, i.e. how far down the
        # optimisation could get. MPTrj does not ship it per frame -- it is
        # derived from `e_per_atom_relaxed` by
        # scripts/utils/add_final_energies.py, which writes it into the row as
        # `final_energy` -- so datasets built before that simply lack it, and
        # the metrics that divide by it stay undefined rather than wrong.
        #
        # Referenced exactly like the label above: it is compared against oracle
        # energies, which DFTOracle references with the same table.
        final_energy = atoms.info.get("final_energy")
        if final_energy is not None:
            data["optimal_energy"] = reference_energy(
                float(final_energy), numbers, self.element_references
            )

        return {
            "numbers": numbers.tolist(),
            "positions": atoms.get_positions().tolist(),
            "cell": np.asarray(atoms.get_cell()).tolist(),
            "pbc": np.asarray(atoms.get_pbc()).tolist(),
            "data": data,
        }


class AseLmdbEnv(AseLmdbMixin, BasicEnv):
    pass


class AseLmdbOptimizationWrapper(AseLmdbMixin, OptimizationWrapper):
    pass
