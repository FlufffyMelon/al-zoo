"""ASE calculator around a GOLF MVE potential.

Lets ASE-driven evaluation harnesses -- matbench-discovery's relaxation in
particular -- run a checkpoint trained by this repo. GOLF checkpoints are not
fairchem checkpoints: ``GOLFTrainer.light_save`` writes a bare ``state_dict``
of the actor with no architecture in it, so the model config has to be supplied
alongside the weights.

Two details matter for the numbers to mean anything:

* **Element references.** Training subtracts per-element reference energies, so
  the model predicts a referenced energy. Anything comparing against DFT totals
  (formation energies, convex-hull distances) needs them added back, which this
  calculator does by default whenever references are given.
* **Stress.** ASE cell filters differentiate with respect to the cell and call
  ``get_stress()``. A model built with ``regress_stress=False`` cannot relax a
  cell; the calculator says so up front instead of failing deep inside the
  optimizer.
"""

from typing import Optional

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from GOLF.data.element_references import resolve_element_references
from GOLF.utils.training_utils import load_checkpoint_with_remapping


def load_mve_model(model_config, checkpoint_path: str, device: str = "cuda"):
    """Rebuild an MVE potential from a hydra model config plus GOLF weights.

    Args:
        model_config: Path to a hydra model yaml (e.g.
            ``configs/model/equiformer_v3_mve.yaml``), or an already-instantiated
            ``nn.Module``.
        checkpoint_path: A ``*_nnp`` file written by ``GOLFTrainer.light_save``.
            Its keys carry the actor's ``nnp.`` prefix, which is stripped on load.
        device: Torch device string.
    """
    if isinstance(model_config, torch.nn.Module):
        model = model_config
    else:
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(str(model_config))
        model = instantiate(cfg)

    load_checkpoint_with_remapping(model, checkpoint_path, map_location=device)
    return model.to(device).eval()


class GOLFMVECalculator(Calculator):
    """ASE calculator exposing energy, forces, stress and the MVE variance.

    ``results`` additionally carries ``forces_variance`` / ``energy_variance``
    (per atom) and ``max_forces_variance``, so an evaluation harness can record
    the model's own uncertainty alongside the relaxation result.
    """

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(
        self,
        model: torch.nn.Module,
        device: str = "cuda",
        element_references=None,
        add_element_references: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.model = model.to(device).eval()
        self.device = device

        self.element_references = resolve_element_references(element_references)
        self.add_element_references = (
            add_element_references and self.element_references is not None
        )
        if self.element_references is not None:
            self.element_references = self.element_references.to(device)

        self.regress_stress = bool(getattr(model, "regress_stress", False))
        if self.regress_stress:
            self.implemented_properties = [*self.implemented_properties, "stress"]

    def _to_data(self, atoms):
        from torch_geometric.data import Batch, Data

        data = Data(
            z=torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long),
            pos=torch.tensor(atoms.get_positions(), dtype=torch.float),
        )
        # [1, 3, 3] / [1, 3] so PyG batching yields [B, 3, 3] / [B, 3]; the
        # model's _prepare_inputs relies on that convention.
        data.cell = torch.tensor(
            np.asarray(atoms.get_cell()), dtype=torch.float
        ).view(1, 3, 3)
        data.pbc = torch.tensor(np.asarray(atoms.get_pbc()), dtype=torch.bool).view(1, 3)
        data.natoms = torch.tensor([len(atoms)], dtype=torch.long)
        return Batch.from_data_list([data]).to(self.device)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        properties = properties or ["energy"]

        if "stress" in properties and not self.regress_stress:
            raise RuntimeError(
                "stress was requested but the model was built with "
                "regress_stress=False. ASE cell filters (FrechetCellFilter, "
                "UnitCellFilter) need it; either set model.regress_stress=true "
                "and retrain, or relax at fixed cell."
            )

        batch = self._to_data(self.atoms)
        outputs = self.model.predict(batch)

        energy = float(outputs["energy"].detach().cpu().reshape(-1)[0])
        if self.add_element_references:
            # Undo the referencing applied to the training labels, so the value
            # is a total energy comparable with DFT.
            z = torch.as_tensor(self.atoms.get_atomic_numbers(), dtype=torch.long)
            energy += float(self.element_references[z.to(self.device)].sum())

        forces = outputs["forces"].detach().cpu().numpy().astype(np.float64)

        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": forces,
        }

        if self.regress_stress and "stress" in outputs:
            # The model emits [B, 9]; ASE wants Voigt 6 in eV/A^3.
            stress = outputs["stress"].detach().cpu().numpy().reshape(3, 3)
            self.results["stress"] = full_3x3_to_voigt_6_stress(
                stress.astype(np.float64)
            )

        # Not ASE properties, but the reason for using an MVE model at all.
        forces_variance = outputs.get("forces_variance")
        if forces_variance is not None:
            fv = forces_variance.detach().cpu().numpy().astype(np.float64)
            self.results["forces_variance"] = fv
            self.results["max_forces_variance"] = float(fv.max()) if fv.size else 0.0
        energy_variance = outputs.get("energy_variance")
        if energy_variance is not None:
            self.results["energy_variance"] = (
                energy_variance.detach().cpu().numpy().astype(np.float64)
            )


def build_mve_calculator(
    model_config,
    checkpoint_path: str,
    device: str = "cuda",
    element_references=None,
    add_element_references: bool = True,
) -> GOLFMVECalculator:
    """One-call construction from a config path and a GOLF checkpoint."""
    model = load_mve_model(model_config, checkpoint_path, device=device)
    return GOLFMVECalculator(
        model=model,
        device=device,
        element_references=element_references,
        add_element_references=add_element_references,
    )
