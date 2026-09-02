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
        # Detach outside training. The conformation optimizer assigns forces
        # straight to `pos.grad`; a tensor that still carries grad_fn pins the
        # whole forward graph for the life of the optimizer, and with a direct
        # force head (where forces come from the forward pass rather than
        # autograd.grad, which drops the graph when create_graph=False) that
        # retains one graph per L-BFGS step per structure until CUDA runs out.
        forces = forces.detach()
        energy = energy.detach()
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
        batch = batch.to(self.device)
        # A stress-regressing model has a fifth output, which does not fit the
        # 4-tuple `forward` contract this actor was written around. Read the
        # dict `predict` returns instead -- it is what `forward` wraps anyway --
        # so the stress reaches the trainer's stress loss and the ASE cell
        # filters. Models without a stress keep the tuple path untouched.
        stress = None
        if getattr(self.nnp, "regress_stress", False) and hasattr(self.nnp, "predict"):
            outputs = self.nnp.predict(batch)
            energy = outputs["energy"]
            forces = outputs["forces"]
            energy_variance = outputs["energy_variance"]
            force_variance = outputs["forces_variance"]
            stress = outputs["stress"]
        else:
            energy, forces, energy_variance, force_variance = self.nnp(batch)
        self._save_last_output(energy, forces)
        if train:
            output = {
                "forces": forces,
                "energy": energy,
                "energy_variance": energy_variance,
                "forces_variance": force_variance,
            }
            if stress is not None:
                output["stress"] = stress
            return output
        # See Actor.forward: detaching at inference is what stops the optimizer
        # from retaining a forward graph per step via pos.grad.
        forces = forces.detach()
        energy = energy.detach()
        energy_variance = energy_variance.detach()
        force_variance = force_variance.detach()
        forces = self._limit_forces_norm(forces, get_atoms_indices_range(batch))

        output = {
            "forces": forces,
            "energy": energy,
            "energy_variance": energy_variance,
            "forces_variance": force_variance,
        }
        if stress is not None:
            output["stress"] = stress.detach()
        return output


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
