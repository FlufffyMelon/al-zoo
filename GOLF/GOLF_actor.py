from typing import List
import torch
import torch.nn as nn
from copy import deepcopy
import os
from concurrent.futures import ThreadPoolExecutor

from GOLF.utils.molecular_utils import get_atoms_indices_range
from GOLF.utils import load_checkpoint_with_remapping

EPS = 1e-8


class BasicActor(nn.Module):
    def __init__(self, forces_norm_limit=None):
        super(BasicActor, self).__init__()
        self.forces_norm_limit = forces_norm_limit

        self.last_energy = None
        self.last_forces = None

    def _save_last_output(self, energy, forces):
        self.last_energy = energy.detach().clone()
        self.last_forces = forces.detach().clone()

    def _get_last_output(self):
        if self.last_energy is None or self.last_forces is None:
            raise ValueError("Last output has not been set yet!")
        return self.last_energy, self.last_forces

    def _limit_forces_norm(self, forces, n_atoms):
        if self.forces_norm_limit is None:
            return forces

        coefficient = torch.ones(
            size=(forces.size(0), 1), dtype=torch.float32, device=forces.device
        )
        for molecule_id in range(n_atoms.size(0) - 1):
            max_norm = (
                torch.linalg.vector_norm(
                    forces[n_atoms[molecule_id] : n_atoms[molecule_id + 1]],
                    dim=-1,
                    keepdims=True,
                )
                .max(dim=1, keepdims=True)
                .values
            )
            max_norm = torch.maximum(
                max_norm, torch.full_like(max_norm, fill_value=EPS, dtype=torch.float32)
            )
            coefficient[n_atoms[molecule_id] : n_atoms[molecule_id + 1]] = (
                torch.minimum(
                    self.forces_norm_limit / max_norm,
                    torch.ones_like(max_norm, dtype=torch.float32),
                )
            )

        return forces * coefficient


class Actor(BasicActor):
    def __init__(
        self,
        nnp: nn.Module,
        forces_norm_limit=None,
        device: int = None,
    ):
        super().__init__(forces_norm_limit)

        if not device:
            self.device = int(os.environ["LOCAL_RANK"])
        else:
            self.device = device

        self.nnp = nnp.to(self.device)

    def forward(self, batch, train=False):
        energy, forces = self.nnp(batch.to(self.device))
        self._save_last_output(energy, forces)
        if train:
            return {"forces": forces, "energy": energy}
        forces = self._limit_forces_norm(forces, get_atoms_indices_range(batch))
        return {"forces": forces, "energy": energy}

    def load(self, filename, remap=True):
        if isinstance(filename, str):
            filename = [filename]

        assert len(filename) == 1, (
            f"Support only one checkpoint but {len(filename)} where given"
        )

        if remap:
            load_checkpoint_with_remapping(
                self.nnp, filename[0], map_location=f"cuda:{self.device}"
            )
        else:
            self.nnp.load_state_dict(
                torch.load(filename[0], map_location=f"cuda:{self.device}")
            )


class ActorMVE(Actor):
    def __init__(
        self,
        nnp: nn.Module,
        forces_norm_limit=None,
        device: int = None,
    ):
        super().__init__(nnp, forces_norm_limit, device)

    def forward(self, batch, train=False):
        energy, forces, energy_variance, force_variance = self.nnp(
            batch.to(self.device)
        )
        self._save_last_output(energy, forces)
        if train:
            return {
                "forces": forces,
                "energy": energy,
                "energy_variance": energy_variance,
                "forces_variance": force_variance,
            }
        forces = self._limit_forces_norm(forces, get_atoms_indices_range(batch))

        return {
            "forces": forces,
            "energy": energy,
            "energy_variance": energy_variance,
            "forces_variance": force_variance,
        }


class ActorDeepEvidential(Actor):
    """
    Actor class for Deep Evidential Regression models.

    This actor wraps a neural network that outputs:
    - energy: Global energy prediction (γ_E)
    - forces: Force predictions via gradient (γ_F)
    - nu: Per-atom ν parameter for evidential regression
    - alpha: Per-atom α parameter for evidential regression
    - beta: Per-atom β parameter for evidential regression

    Uncertainty estimates can be computed as:
    - Aleatoric: β / (α - 1)
    - Epistemic: β / (ν * (α - 1))
    """

    def __init__(
        self,
        nnp: nn.Module,
        forces_norm_limit=None,
        device: int = None,
    ):
        super().__init__(nnp, forces_norm_limit, device)

    def forward(self, batch, train=False):
        energy, forces, nu, alpha, beta = self.nnp(batch.to(self.device))
        self._save_last_output(energy, forces)

        if train:
            return {
                "forces": forces,
                "energy": energy,
                "nu": nu,
                "alpha": alpha,
                "beta": beta,
            }

        forces = forces.detach()
        forces = self._limit_forces_norm(forces, get_atoms_indices_range(batch))

        # Compute uncertainties for inference
        aleatoric = beta / (alpha - 1 + 1e-8)
        epistemic = beta / (nu * (alpha - 1) + 1e-8)

        return {
            "forces": forces,
            "energy": energy,
            "nu": nu,
            "alpha": alpha,
            "beta": beta,
            "aleatoric_uncertainty": aleatoric,
            "epistemic_uncertainty": epistemic,
        }


class EnsembleOfActors(BasicActor):
    def __init__(
        self,
        nnp: nn.Module,
        devices: List[int],
        forces_norm_limit=None,
    ):
        super().__init__(forces_norm_limit)

        self.devices = devices
        # Verify device availability
        for device in devices:
            if not torch.cuda.is_available() or device >= torch.cuda.device_count():
                raise RuntimeError(f"Device {device} is not available")

        # Create models on each device
        self.nnp = nn.ModuleList([deepcopy(nnp).to(device) for device in devices])

    def _predict_single_model(self, model, batch_gpu, train=False):
        """Function for prediction on a single model"""
        if train:
            energy, forces = model(batch_gpu)
        else:
            with torch.no_grad():
                energy, forces = model(batch_gpu)

        return energy.cpu(), forces.cpu()

    def forward(self, batch, train=False):
        gpu_batches = {}
        # Clone and send batch to the devie to avoid error in async call
        for device in set(self.devices):
            gpu_batches[device] = batch.clone().to(device)

        # Use ThreadPoolExecutor for asynchronous inference
        with ThreadPoolExecutor(max_workers=len(self.nnp)) as executor:
            futures = [
                executor.submit(
                    self._predict_single_model, model, gpu_batches[device], train
                )
                for model, device in zip(self.nnp, self.devices)
            ]
            results = [f.result() for f in futures]  # Block and collect results

        # Combine results from all models
        all_energies = []
        all_forces = []
        for energy, forces in results:
            all_energies.append(energy)
            all_forces.append(forces)

        # Average the results
        energy_ensemble = torch.stack(all_energies)
        forces_ensemble = torch.stack(all_forces)
        energy = energy_ensemble.mean(dim=0)
        forces = forces_ensemble.mean(dim=0)

        self._save_last_output(energy, forces)

        if train:
            return {"forces": all_forces, "energy": all_energies}
        forces = self._limit_forces_norm(forces, get_atoms_indices_range(batch))

        return {
            "forces": forces,
            "energy": energy,
            "energy_ensemble": energy_ensemble,
            "forces_ensemble": forces_ensemble,
        }

    def load(self, filenames, remap=True):
        assert len(filenames) == len(self.devices), (
            f"Number of filenames ({len(filenames)}) and ensemble size ({len(self.devices)}) does not match"
        )

        for nnp, filename, device in zip(self.nnp, filenames, self.devices):
            if remap:
                load_checkpoint_with_remapping(
                    nnp, filename, map_location=f"cuda:{device}"
                )
            else:
                nnp.load_state_dict(torch.load(filename, map_location=f"cuda:{device}"))


class ActorEnsembleHeads(Actor):
    """Actor for DimeNetPlusPlusEnsembleHeads.

    The wrapped model returns ``(energy, forces, energy_variance, force_variance)``
    with the same key names as ActorMVE, so the MVE trainer path (NLLLossMVE
    force loss) and MVE-style oracle work unchanged.
    """

    def __init__(
        self,
        nnp: nn.Module,
        forces_norm_limit=None,
        device: int = None,
    ):
        super().__init__(nnp, forces_norm_limit, device)

    def forward(self, batch, train=False):
        energy, forces, energy_variance, force_variance = self.nnp(
            batch.to(self.device)
        )
        self._save_last_output(energy, forces)
        if train:
            return {
                "forces": forces,
                "energy": energy,
                "energy_variance": energy_variance,
                "forces_variance": force_variance,
            }
        forces = self._limit_forces_norm(forces, get_atoms_indices_range(batch))
        return {
            "forces": forces,
            "energy": energy,
            "energy_variance": energy_variance,
            "forces_variance": force_variance,
        }


class ActorLLPR(Actor):
    """Actor for DimeNetPlusPlusLLPR.

    The wrapped model returns ``(energy, forces, energy_uncertainty)`` once
    the Cholesky factor has been computed (i.e. after the first LLPR
    recompute cycle).  Before that, ``energy_uncertainty`` is ``None`` and
    is not included in the output dict.

    Exposes pass-through helpers so the pipeline hook can reach the NNP's
    covariance / calibration methods without caring about DDP wrapping.
    """

    def __init__(
        self,
        nnp: nn.Module,
        forces_norm_limit=None,
        device: int = None,
    ):
        super().__init__(nnp, forces_norm_limit, device)

    def _nnp_module(self):
        """Return the unwrapped NNP (handles DDP ``module`` wrapper)."""
        nnp = self.nnp
        if hasattr(nnp, "module"):
            return nnp.module
        return nnp

    def forward(self, batch, train=False):
        result = self.nnp(batch.to(self.device))
        # result is either (energy, forces, uncertainty) or (energy, forces, None)
        energy, forces, energy_uncertainty = result
        self._save_last_output(energy, forces)

        if train:
            out = {"forces": forces, "energy": energy}
            if energy_uncertainty is not None:
                out["energy_uncertainty"] = energy_uncertainty
            return out

        forces = self._limit_forces_norm(forces, get_atoms_indices_range(batch))
        out = {"forces": forces, "energy": energy}
        if energy_uncertainty is not None:
            out["energy_uncertainty"] = energy_uncertainty
        return out

    # ------------------------------------------------------------------
    # Pass-through helpers for the pipeline LLPR recompute hook
    # ------------------------------------------------------------------

    def reset_covariance(self) -> None:
        self._nnp_module().reset_covariance()

    def accumulate_covariance(self, batch) -> None:
        self._nnp_module().accumulate_covariance(batch.to(self.device))

    def finalize_covariance(self, distributed: bool = False) -> None:
        self._nnp_module().finalize_covariance(distributed=distributed)

    def compute_cholesky(self) -> None:
        self._nnp_module().compute_cholesky()

    def reset_multiplier(self) -> None:
        self._nnp_module().reset_multiplier()

    def calibrate_multiplier(
        self, residuals, uncertainties, method="squared_residuals", distributed=True
    ) -> None:
        self._nnp_module().calibrate_multiplier(
            residuals, uncertainties, method=method, distributed=distributed
        )

    @property
    def ll_regularizer(self) -> "torch.Tensor":
        return self._nnp_module().ll_regularizer

    @property
    def ll_multiplier(self) -> "torch.Tensor":
        return self._nnp_module().ll_multiplier

    # ------------------------------------------------------------------
    # Force-branch pass-through helpers
    # ------------------------------------------------------------------

    def reset_force_covariance(self) -> None:
        self._nnp_module().reset_force_covariance()

    def accumulate_force_covariance(self, batch, chunk_size: int = 0) -> None:
        self._nnp_module().accumulate_force_covariance(batch.to(self.device), chunk_size=chunk_size)

    def finalize_force_covariance(self, distributed: bool = False) -> None:
        self._nnp_module().finalize_force_covariance(distributed=distributed)

    def compute_force_cholesky(self) -> None:
        self._nnp_module().compute_force_cholesky()

    def reset_force_multiplier(self) -> None:
        self._nnp_module().reset_force_multiplier()

    def calibrate_force_multiplier(
        self, residuals, uncertainties, method="squared_residuals", distributed=True
    ) -> None:
        self._nnp_module().calibrate_force_multiplier(
            residuals, uncertainties, method=method, distributed=distributed
        )

    def predict_with_force_uncertainty(self, batch, chunk_size: int = 0):
        """Return (energy, forces, sigma_components) with sigma shape (n_atoms, 3)."""
        return self._nnp_module().predict_with_force_uncertainty(
            batch.to(self.device), chunk_size=chunk_size
        )

    def force_uncertainty(self, batch, chunk_size: int = 0) -> "torch.Tensor":
        """Per-atom isotropic force uncertainty, shape (n_atoms,)."""
        _, _, sigma_components = self.predict_with_force_uncertainty(
            batch, chunk_size=chunk_size
        )
        return self._nnp_module().per_atom_force_uncertainty(sigma_components).detach()

    @property
    def ll_force_regularizer(self) -> "torch.Tensor":
        return self._nnp_module().ll_force_regularizer

    @property
    def ll_force_multiplier(self) -> "torch.Tensor":
        return self._nnp_module().ll_force_multiplier


# KCALMOL_2_HARTREE = 627.5
# class RdkitActor(nn.Module):
#     def __init__(self, env):
#         super().__init__()
#         self.env = env

#     def forward(self, batch, active_optimizers_ids=None, train=False):
#         if active_optimizers_ids is None:
#             opt_ids = list(range(self.env.n_parallel))
#         else:
#             opt_ids = active_optimizers_ids

#         # Update atoms inside env
#         current_coordinates = [
#             self.env.unwrapped.atoms[idx].get_positions() for idx in opt_ids
#         ]
#         n_atoms = scatter(
#             torch.ones_like(batch.batch), batch.batch, dim_size=batch.batch_size
#         )
#         new_coordinates = torch.split(
#             batch.pos.detach().cpu(),
#             n_atoms.tolist(),
#         )
#         assert len(new_coordinates) == len(opt_ids)
#         new_coordinates = [
#             np.float64(new_coordinates[i].numpy()) for i in range(len(opt_ids))
#         ]
#         # Update coordinates inside env
#         self.env.surrogate_oracle.update_coordinates(new_coordinates, indices=opt_ids)
#         energies, forces = self.env.surrogate_oracle.calculate_energies_forces(
#             indices=opt_ids
#         )

#         # Restore original coordinates
#         self.env.surrogate_oracle.update_coordinates(
#             current_coordinates, indices=opt_ids
#         )

#         # Forces in (kcal/mol)/angstrom. Transform into hartree/angstrom.
#         forces = torch.cat(
#             [torch.tensor(force / KCALMOL_2_HARTREE) for force in forces]
#         )

#         return {"forces": forces, "energy": torch.tensor(energies)}
