from __future__ import annotations

import os
from abc import ABC, abstractmethod
from copy import deepcopy

import numpy as np
import torch
from rdkit.Chem import AddHs, AllChem, Conformer, MolFromSmiles
from torch_geometric.data import Batch
from torch_scatter import scatter

from GOLF.env.xyz2mol import set_coordinates
from GOLF.uncertainty.thresholding import ThresholdStrategy
from GOLF.uncertainty.uncertainty_metrics import (
    compute_force_cosine_similarity,
    compute_uncertainty_feature,
    resolve_uncertainty_feature_name,
)
from GOLF.utils.openff_utils import get_openff_energy_and_forces

class BasicOracle:
    def __init__(self, model):
        self.model = model

    def load(self, filename, device):
        self.model.load_state_dict(
            torch.load(f"{filename}_oracle", map_location=f"cuda:{device}")
        )

    def save(self, filename):
        torch.save(self.model.state_dict(), f"{filename}_oracle")


class NeuralOracle(BasicOracle, ABC):
    """Common base for disagreement-based neural surrogate oracles.

    Subclasses implement ``score_batch`` and return per-molecule uncertainty
    scores that are consumed by ``threshold_strategy``.
    """

    def __init__(
        self,
        model,
        noise_interpolation_factor,
        tau,
        threshold_strategy: ThresholdStrategy,
        baseline_checkpoints=None,
        checkpoint=None,
        remap=True,
        delta_energy_thresh=None,
        mean_force_cos_thresh=None,
        verbose: bool = False,
    ):
        super().__init__(model)
        self.model = deepcopy(model)
        self.noise_interpolation_factor = noise_interpolation_factor
        self.baseline_checkpoints = baseline_checkpoints
        self.tau = tau
        self.threshold_strategy = threshold_strategy
        self.delta_energy_thresh = delta_energy_thresh
        self.mean_force_cos_thresh = mean_force_cos_thresh
        self.verbose = verbose

        if checkpoint is not None:
            self.model.load(checkpoint, remap=remap)
        else:
            self.initialize_weights()

    def calculate_energy_forces(self, molecules, indices=None):
        if indices is None:
            indices = np.arange(len(molecules))
        batch = Batch.from_data_list(molecules)
        output = self.model(batch)
        return (
            output["energy"].detach().cpu(),
            output["forces"].detach().cpu(),
            batch.batch.cpu(),
        )

    @abstractmethod
    def score_batch(
        self,
        online_forces: torch.Tensor,
        oracle_forces: torch.Tensor,
        batch_indices: torch.Tensor,
        online_energy: torch.Tensor,
        oracle_energy: torch.Tensor,
        n_atoms: torch.Tensor,
    ) -> np.ndarray:
        """Return per-molecule uncertainty scores."""

    def get_uncertainty_scores(
        self,
        selected_actions,
        previous_molecules,
    ) -> np.ndarray:
        """Compute per-molecule uncertainty scores for current batch state."""
        online_forces = selected_actions["forces"]
        online_energy = selected_actions["energy"]
        oracle_energy, oracle_forces, batch_indices = self.calculate_energy_forces(
            previous_molecules
        )
        n_atoms = torch.tensor(
            [mol.num_nodes for mol in previous_molecules], dtype=torch.long
        )
        return np.asarray(
            self.score_batch(
                online_forces=online_forces,
                oracle_forces=oracle_forces,
                batch_indices=batch_indices,
                online_energy=online_energy,
                oracle_energy=oracle_energy,
                n_atoms=n_atoms,
            ),
            dtype=float,
        ).ravel()

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        online_forces = selected_actions["forces"]
        online_energy = selected_actions["energy"]
        oracle_energy, oracle_forces, batch_indices = self.calculate_energy_forces(
            previous_molecules
        )
        n_atoms = torch.tensor(
            [mol.num_nodes for mol in previous_molecules], dtype=torch.long
        )
        scores = np.asarray(
            self.score_batch(
                online_forces=online_forces,
                oracle_forces=oracle_forces,
                batch_indices=batch_indices,
                online_energy=online_energy,
                oracle_energy=oracle_energy,
                n_atoms=n_atoms,
            ),
            dtype=float,
        ).ravel()

        info = kwargs.get("info", {})
        info["uncertainty_scores"] = scores
        steps = np.asarray(
            info.get("env_steps", [0] * len(previous_molecules)),
            dtype=int,
        )
        dft_criterion = self.threshold_strategy.should_flag_batch(scores, steps)

        if self.mean_force_cos_thresh is not None:
            mean_force_cos = compute_force_cosine_similarity(
                oracle_forces, online_forces, batch_indices, aggregation="mean"
            )
            dft_criterion = dft_criterion & (
                mean_force_cos < self.mean_force_cos_thresh
            ).numpy()

        if self.delta_energy_thresh is not None:
            energy, _, _ = self.calculate_energy_forces(molecules)
            energy_delta = oracle_energy - energy
            dft_criterion = dft_criterion & (
                energy_delta < -abs(self.delta_energy_thresh)
            ).numpy()

        if self.verbose:
            print(f"scores: {scores}")
            print(f"dft_criterion: {dft_criterion}")
            print("-" * 40)
        return dft_criterion

    def initialize_weights(self):
        model_state = self.model.state_dict()

        if self.baseline_checkpoints is not None:
            model_tmp = deepcopy(self.model)
            model_tmp.load(self.baseline_checkpoints[0])
            model_state = model_tmp.state_dict()
            for checkpoint_path in self.baseline_checkpoints[1:]:
                model_tmp.load(checkpoint_path)
                for key in model_state:
                    model_state[key] = (
                        self.tau * model_state[key]
                        + (1 - self.tau) * model_tmp.state_dict()[key]
                    )
        else:
            tau = 1 - self.noise_interpolation_factor
            random_state = {k: torch.randn_like(v) for k, v in model_state.items()}
            for key in model_state:
                model_state[key] = (
                    tau * model_state[key] + (1 - tau) * random_state[key]
                )

        self.model.load_state_dict(model_state)

    def update_model(self, new_model):
        for new_param, param in zip(new_model.parameters(), self.model.parameters()):
            param.data.copy_(self.tau * param.data + (1 - self.tau) * new_param.data)


class SingleFeatureOracle(NeuralOracle):
    """Neural oracle with uncertainty = one selected disagreement feature."""

    def __init__(
        self,
        model,
        noise_interpolation_factor,
        tau,
        threshold_strategy: ThresholdStrategy,
        feature_name: str = "force_abs_error",
        aggregation: str | None = "mean",
        baseline_checkpoints=None,
        checkpoint=None,
        remap=True,
        delta_energy_thresh=None,
        mean_force_cos_thresh=None,
        verbose: bool = False,
    ):
        super().__init__(
            model=model,
            noise_interpolation_factor=noise_interpolation_factor,
            tau=tau,
            threshold_strategy=threshold_strategy,
            baseline_checkpoints=baseline_checkpoints,
            checkpoint=checkpoint,
            remap=remap,
            delta_energy_thresh=delta_energy_thresh,
            mean_force_cos_thresh=mean_force_cos_thresh,
            verbose=verbose,
        )
        self.feature_name = resolve_uncertainty_feature_name(feature_name, aggregation)
        self.aggregation = aggregation

    def score_batch(
        self,
        online_forces: torch.Tensor,
        oracle_forces: torch.Tensor,
        batch_indices: torch.Tensor,
        online_energy: torch.Tensor,
        oracle_energy: torch.Tensor,
        n_atoms: torch.Tensor,
    ) -> np.ndarray:
        scores = compute_uncertainty_feature(
            feature_name=self.feature_name,
            aggregation=None,
            neural_forces=oracle_forces,
            online_forces=online_forces,
            batch_indices=batch_indices,
            neural_energy=oracle_energy,
            online_energy=online_energy,
            n_atoms=n_atoms,
        )
        return scores.detach().cpu().numpy()


class RdkitOracle(BasicOracle):
    def __init__(
        self,
        model,
        forcefield: str = "MMFF",
        minimize_max_its: int = 0,
        verbose: bool = False,
    ):
        super().__init__(model=None)
        assert forcefield in {"MMFF", "UFF"}, "forcefield must be 'MMFF' or 'UFF'"
        self.forcefield = forcefield
        self.minimize_max_its = int(minimize_max_its)
        self.verbose = verbose

    def _make_rdkit_mol(self, smiles, data):
        assert smiles is not None, "SMILES is required to build RDKit molecule"
        mol = MolFromSmiles(smiles)
        mol = AddHs(mol)
        num_atoms = getattr(data, "num_nodes", None) or len(data.z)
        mol.AddConformer(Conformer(num_atoms))
        set_coordinates(mol, data.pos.double().numpy())
        return mol

    def _get_forcefield(self, mol):
        if self.forcefield == "MMFF":
            return AllChem.MMFFGetMoleculeForceField(
                mol, AllChem.MMFFGetMoleculeProperties(mol), confId=0
            )
        return AllChem.UFFGetMoleculeForceField(mol, confId=0)

    def calculate_energy_forces(self, molecules, smiles_list=None, indices=None):
        if indices is None:
            indices = np.arange(len(molecules))
        energies = np.zeros(len(indices), dtype=float)
        forces = [None] * len(indices)
        for out_i, idx in enumerate(indices):
            smiles = smiles_list[idx]
            rd_mol = self._make_rdkit_mol(smiles, molecules[idx])
            ff = self._get_forcefield(rd_mol)
            ff.Initialize()
            if self.minimize_max_its > 0:
                ff.Minimize(maxIts=self.minimize_max_its)
            energies[out_i] = float(ff.CalcEnergy())
            grad = np.asarray(ff.CalcGrad(), dtype=np.float32).reshape(
                (rd_mol.GetNumAtoms(), 3)
            )
            forces[out_i] = -grad
        return energies, forces

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        previous_energy, _ = self.calculate_energy_forces(
            previous_molecules, smiles_list=kwargs["smiles"]
        )
        energy, _ = self.calculate_energy_forces(
            molecules, smiles_list=kwargs["smiles"]
        )
        return (previous_energy - energy) < 0

    def load(self, filename, device=None):
        return None

    def save(self, filename):
        return None


class OpenFFOracle(BasicOracle):
    def __init__(
        self,
        model,
        forcefield: str = "openff-2.0.0.offxml",
        platform: str = None,
        verbose: bool = False,
    ):
        super().__init__(model=None)
        self.forcefield = forcefield
        self.platform = platform
        self.verbose = verbose

    def calculate_energy_forces(self, molecules, smiles_list=None, indices=None):
        if indices is None:
            indices = np.arange(len(molecules))
        energies = np.zeros(len(indices), dtype=float)
        forces = [None] * len(indices)
        for out_i, idx in enumerate(indices):
            smiles = smiles_list[idx]
            positions = molecules[idx].pos.double().numpy()
            try:
                energy, force = get_openff_energy_and_forces(
                    smiles=smiles,
                    positions=positions,
                    forcefield_name=self.forcefield,
                    platform=self.platform,
                )
                energies[out_i] = energy
                forces[out_i] = force
            except UnsupportedElementError:
                energies[out_i] = np.nan
                forces[out_i] = None
        return energies, forces

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        previous_energy, _ = self.calculate_energy_forces(
            previous_molecules, smiles_list=kwargs["smiles"]
        )
        energy, _ = self.calculate_energy_forces(
            molecules, smiles_list=kwargs["smiles"]
        )
        energy_delta = previous_energy - energy
        assert not np.any(np.isnan(energy_delta)), "Energy delta is NaN"
        return energy_delta < 0

    def load(self, filename, device=None):
        return None

    def save(self, filename):
        return None


class EnsembleOracle(BasicOracle):
    def __init__(
        self,
        model,
        energy_threshold_strategy: ThresholdStrategy = None,
        force_threshold_strategy: ThresholdStrategy = None,
        verbose: bool = False,
    ):
        super().__init__(model)
        assert (
            energy_threshold_strategy is not None
            or force_threshold_strategy is not None
        ), "At least one threshold strategy must be provided"
        self.energy_threshold_strategy = energy_threshold_strategy
        self.force_threshold_strategy = force_threshold_strategy
        self.verbose = verbose

    def calculate_energy_forces(self, molecules, indices=None):
        if indices is None:
            indices = np.arange(len(molecules))
        batch = Batch.from_data_list(molecules)
        output = self.model(batch)
        assert (
            output.get("energy_ensemble", None) is not None
            and output.get("forces_ensemble", None) is not None
        ), "Ensemble architecture of the model must be used with this type of oracle"
        return (
            output["energy_ensemble"].detach().cpu(),
            output["forces_ensemble"].detach().cpu(),
        )

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        previous_ensemble_energy, forces_ensemble = self.calculate_energy_forces(
            previous_molecules
        )
        info = kwargs.get("info", {})
        steps = np.array(
            info.get("env_steps", [0] * len(previous_molecules)), dtype=int
        )
        n_atoms = torch.tensor([mol.num_nodes for mol in molecules], dtype=torch.long)

        energy_criterion = None
        if self.energy_threshold_strategy is not None:
            energies_std = torch.std(previous_ensemble_energy, dim=0)
            rho_energies = (energies_std / torch.sqrt(n_atoms)).numpy()
            energy_criterion = self.energy_threshold_strategy.should_flag_batch(
                rho_energies, steps
            )
            info["energy_dispersion"] = rho_energies

        force_criterion = None
        if self.force_threshold_strategy is not None:
            batch_idx = torch.repeat_interleave(torch.arange(len(molecules)), n_atoms)
            force_magnitudes = torch.norm(forces_ensemble, dim=2)
            force_magnitudes_std = torch.std(force_magnitudes, dim=0)
            rho_force_magnitudes = scatter(
                force_magnitudes_std, batch_idx, dim=0, reduce="max"
            ).numpy()
            force_criterion = self.force_threshold_strategy.should_flag_batch(
                rho_force_magnitudes, steps
            )
            info["force_magnitude_dispersion"] = rho_force_magnitudes

        if energy_criterion is not None and force_criterion is not None:
            return energy_criterion | force_criterion
        if energy_criterion is not None:
            return energy_criterion
        return force_criterion

    def save(self, filename):
        for i, model in enumerate(self.model.nnp):
            torch.save(model.state_dict(), f"{filename}_oracle_{i + 1}")


class MVEOracle(BasicOracle):
    def __init__(
        self,
        model,
        energy_threshold_strategy: ThresholdStrategy = None,
        force_threshold_strategy: ThresholdStrategy = None,
        verbose: bool = True,
    ):
        super().__init__(model)
        assert (
            energy_threshold_strategy is not None
            or force_threshold_strategy is not None
        ), "At least one threshold strategy must be provided"
        self.energy_threshold_strategy = energy_threshold_strategy
        self.force_threshold_strategy = force_threshold_strategy
        self.verbose = verbose

    def calculate_energy_forces(self, molecules, indices=None):
        if indices is None:
            indices = np.arange(len(molecules))
        batch = Batch.from_data_list(molecules)
        output = self.model(batch)
        assert (
            output.get("energy_variance", None) is not None
            and output.get("forces_variance", None) is not None
        ), "MVE architecture of the model must be used with this type of oracle"
        return (
            output["energy_variance"].detach().cpu(),
            output["forces_variance"].detach().cpu(),
        )

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        previous_energy_variance, previous_forces_variance = self.calculate_energy_forces(
            previous_molecules
        )
        info = kwargs.get("info", {})
        steps = np.array(
            info.get("env_steps", [0] * len(previous_molecules)), dtype=int
        )
        n_atoms = torch.tensor([mol.num_nodes for mol in molecules], dtype=torch.long)
        batch_idx = torch.repeat_interleave(torch.arange(len(molecules)), n_atoms)

        energy_criterion = None
        if self.energy_threshold_strategy is not None:
            # SUM, not max: the predicted energy is a sum of per-atom
            # contributions, so treating those as independent makes the
            # molecular variance additive. This is the reduction the energy head
            # was actually trained under (NLLLossMVE(target="energy")) and the
            # one `energy_variance_sum` in scripts/utils/compute_uncertainty.py
            # uses. A max would score a single atom's variance against a
            # molecular energy residual -- a different quantity from the one the
            # head was fitted to. The force branch below keeps max: force
            # uncertainty is per-atom and "the worst atom" is a sensible
            # molecular criterion, and every earlier MVE run used it.
            rho_energies = scatter(
                previous_energy_variance, batch_idx, dim=0, reduce="sum"
            ).numpy()
            energy_criterion = self.energy_threshold_strategy.should_flag_batch(
                rho_energies, steps
            )
            info["energy_dispersion"] = rho_energies

        force_criterion = None
        if self.force_threshold_strategy is not None:
            rho_forces = scatter(
                previous_forces_variance, batch_idx, dim=0, reduce="max"
            ).numpy()
            force_criterion = self.force_threshold_strategy.should_flag_batch(
                rho_forces, steps
            )
            info["force_magnitude_dispersion"] = rho_forces

        if energy_criterion is not None and force_criterion is not None:
            return energy_criterion | force_criterion
        if energy_criterion is not None:
            return energy_criterion
        return force_criterion


class DeepEvidentialOracle(BasicOracle):
    """Surrogate oracle for Deep Evidential Regression models.

    The wrapped actor (``ActorDeepEvidential``) exposes per-atom
    ``epistemic_uncertainty`` and ``aleatoric_uncertainty`` derived from the
    evidential parameters (nu, alpha, beta). This oracle reduces them to a
    per-molecule score (max over atoms) and flags a conformation for DFT
    recomputation when the score exceeds the configured threshold. Epistemic
    uncertainty (reducible / model uncertainty) is the natural signal for
    active-learning selection; aleatoric thresholding is optional.
    """

    def __init__(
        self,
        model,
        epistemic_threshold_strategy: ThresholdStrategy = None,
        aleatoric_threshold_strategy: ThresholdStrategy = None,
        verbose: bool = True,
    ):
        super().__init__(model)
        assert (
            epistemic_threshold_strategy is not None
            or aleatoric_threshold_strategy is not None
        ), "At least one threshold strategy must be provided"
        self.epistemic_threshold_strategy = epistemic_threshold_strategy
        self.aleatoric_threshold_strategy = aleatoric_threshold_strategy
        self.verbose = verbose

    def calculate_uncertainties(self, molecules, indices=None):
        if indices is None:
            indices = np.arange(len(molecules))
        batch = Batch.from_data_list(molecules)
        output = self.model(batch)
        assert (
            output.get("epistemic_uncertainty", None) is not None
            and output.get("aleatoric_uncertainty", None) is not None
        ), "Deep Evidential architecture of the model must be used with this type of oracle"
        return (
            output["epistemic_uncertainty"].detach().cpu(),
            output["aleatoric_uncertainty"].detach().cpu(),
        )

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        previous_epistemic, previous_aleatoric = self.calculate_uncertainties(
            previous_molecules
        )
        info = kwargs.get("info", {})
        steps = np.array(
            info.get("env_steps", [0] * len(previous_molecules)), dtype=int
        )
        n_atoms = torch.tensor([mol.num_nodes for mol in molecules], dtype=torch.long)
        batch_idx = torch.repeat_interleave(torch.arange(len(molecules)), n_atoms)

        epistemic_criterion = None
        if self.epistemic_threshold_strategy is not None:
            rho_epistemic = scatter(
                previous_epistemic, batch_idx, dim=0, reduce="max"
            ).numpy()
            epistemic_criterion = self.epistemic_threshold_strategy.should_flag_batch(
                rho_epistemic, steps
            )
            info["epistemic_dispersion"] = rho_epistemic

        aleatoric_criterion = None
        if self.aleatoric_threshold_strategy is not None:
            rho_aleatoric = scatter(
                previous_aleatoric, batch_idx, dim=0, reduce="max"
            ).numpy()
            aleatoric_criterion = self.aleatoric_threshold_strategy.should_flag_batch(
                rho_aleatoric, steps
            )
            info["aleatoric_dispersion"] = rho_aleatoric

        if epistemic_criterion is not None and aleatoric_criterion is not None:
            return epistemic_criterion | aleatoric_criterion
        if epistemic_criterion is not None:
            return epistemic_criterion
        return aleatoric_criterion


class LLPROracle(BasicOracle):
    """Surrogate oracle for LLPR (Last Layer Prediction Rigidity) models.

    Uses the per-molecule energy uncertainty σ_E produced by
    ``DimeNetPlusPlusLLPR`` / ``ActorLLPR`` as the AL acquisition signal.

    The signal is the raw σ_E value (already calibrated by α).  It is
    compared against ``energy_threshold_strategy`` and the per-molecule
    value is written to ``info["energy_dispersion"]``, which matches the
    key expected by ``calibration.calibrate_threshold(signal="energy")``.
    """

    def __init__(
        self,
        model,
        energy_threshold_strategy: "ThresholdStrategy" = None,
        verbose: bool = False,
    ):
        super().__init__(model)
        assert energy_threshold_strategy is not None, (
            "LLPROracle requires an energy_threshold_strategy"
        )
        self.energy_threshold_strategy = energy_threshold_strategy
        self.verbose = verbose

    def calculate_uncertainty(self, molecules, indices=None):
        """Return per-molecule energy uncertainty from the LLPR actor.

        Returns
        -------
        torch.Tensor
            Shape ``(n_mols,)``.
        """
        if indices is None:
            indices = np.arange(len(molecules))
        batch = Batch.from_data_list([molecules[i] for i in indices])
        output = self.model(batch)
        assert output.get("energy_uncertainty", None) is not None, (
            "LLPR architecture (ActorLLPR + DimeNetPlusPlusLLPR) must be used "
            "with LLPROracle. energy_uncertainty was None — did you run the "
            "covariance recompute hook before this?"
        )
        return output["energy_uncertainty"].detach().cpu()

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        energy_uncertainty = self.calculate_uncertainty(previous_molecules)

        info = kwargs.get("info", {})
        steps = np.array(
            info.get("env_steps", [0] * len(previous_molecules)), dtype=int
        )

        rho = energy_uncertainty.numpy()
        energy_criterion = self.energy_threshold_strategy.should_flag_batch(rho, steps)
        info["energy_dispersion"] = rho

        if self.verbose:
            print(f"[LLPROracle] σ_E: {rho}")
            print(f"[LLPROracle] flag: {energy_criterion}")
            print("-" * 40)

        return energy_criterion

    def load(self, filename, device=None):
        # LLPR buffers live inside the actor's NNP state_dict (saved by
        # light_save).  The actor is loaded by the pipeline; nothing extra here.
        return None

    def save(self, filename):
        # Buffers are persisted as part of the NNP checkpoint; no separate file.
        return None


class LLPRForceOracle(BasicOracle):
    """Surrogate oracle for the LLPR force-uncertainty branch.

    Uses the per-atom force uncertainty σ_F produced by ``DimeNetPlusPlusLLPR``
    / ``ActorLLPR`` as the AL acquisition signal.  Per-atom values are reduced
    to per-molecule with scatter-max (matching MVEOracle and EnsembleHeadsOracle)
    and the result is written to ``info["force_magnitude_dispersion"]``, which
    is the key expected by ``calibration.calibrate_threshold(signal="force")``.
    """

    def __init__(
        self,
        model,
        force_threshold_strategy=None,
        jacobian_chunk_size: int = 0,
        verbose: bool = False,
    ):
        super().__init__(model)
        assert force_threshold_strategy is not None, (
            "LLPRForceOracle requires a force_threshold_strategy"
        )
        self.force_threshold_strategy = force_threshold_strategy
        self.jacobian_chunk_size = jacobian_chunk_size
        self.verbose = verbose

    def calculate_uncertainty(self, molecules, indices=None):
        """Return per-molecule force uncertainty (max over atoms) from the LLPR actor.

        Returns
        -------
        torch.Tensor
            Shape ``(n_mols,)``, CPU.
        """
        if indices is None:
            indices = np.arange(len(molecules))
        batch = Batch.from_data_list([molecules[i] for i in indices])
        assert self.model._nnp_module().ll_force_cholesky.abs().sum() > 0, (
            "LLPRForceOracle: ll_force_cholesky is all-zero — "
            "_llpr_recompute with branch='forces' must run before this oracle is used."
        )
        # Per-atom isotropic σ_F, shape (n_atoms,). The actor moves the batch to
        # its own device, so the batch index has to be read back on cpu too.
        sigma_atoms = self.model.force_uncertainty(
            batch, chunk_size=self.jacobian_chunk_size
        ).cpu()
        # Reduce to per-molecule via max over atoms (matches the other force oracles).
        return scatter(sigma_atoms, batch.batch.cpu(), dim=0, reduce="max")

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        rho = self.calculate_uncertainty(previous_molecules).numpy()

        info = kwargs.get("info", {})
        steps = np.array(
            info.get("env_steps", [0] * len(previous_molecules)), dtype=int
        )

        force_criterion = self.force_threshold_strategy.should_flag_batch(rho, steps)
        info["force_magnitude_dispersion"] = rho

        if self.verbose:
            print(f"[LLPRForceOracle] σ_F (max/mol): {rho}")
            print(f"[LLPRForceOracle] flag: {force_criterion}")
            print("-" * 40)

        return force_criterion

    def load(self, filename, device=None):
        # LLPR buffers live inside the actor's NNP state_dict (saved by
        # light_save).  The actor is loaded by the pipeline; nothing extra here.
        return None

    def save(self, filename):
        # Buffers are persisted as part of the NNP checkpoint; no separate file.
        return None


class EnsembleHeadsOracle(MVEOracle):
    """Surrogate oracle for DimeNetPlusPlusEnsembleHeads / ActorEnsembleHeads.

    The actor emits ``forces_variance`` (per-atom isotropic variance, shape
    [num_atoms]) and ``energy_variance`` (per-MOLECULE variance, shape
    [num_mols]) — same key names as MVE but note that energy_variance here is
    already reduced to molecule level (not per-atom), so it is used directly
    without a scatter-max step.

    force_threshold_strategy: acquisition signal is max per-molecule force
    variance (scatter-max over atoms, inherited from MVEOracle).
    energy_threshold_strategy: acquisition signal is per-molecule energy
    variance (no scatter needed — already per-molecule).
    """

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        previous_energy_variance, previous_forces_variance = self.calculate_energy_forces(
            previous_molecules
        )
        info = kwargs.get("info", {})
        steps = np.array(
            info.get("env_steps", [0] * len(previous_molecules)), dtype=int
        )
        n_atoms = torch.tensor([mol.num_nodes for mol in molecules], dtype=torch.long)
        batch_idx = torch.repeat_interleave(torch.arange(len(molecules)), n_atoms)

        energy_criterion = None
        if self.energy_threshold_strategy is not None:
            # energy_variance is already per-molecule — no scatter needed
            rho_energies = previous_energy_variance.numpy()
            energy_criterion = self.energy_threshold_strategy.should_flag_batch(
                rho_energies, steps
            )
            info["energy_dispersion"] = rho_energies

        force_criterion = None
        if self.force_threshold_strategy is not None:
            rho_forces = scatter(
                previous_forces_variance, batch_idx, dim=0, reduce="max"
            ).numpy()
            force_criterion = self.force_threshold_strategy.should_flag_batch(
                rho_forces, steps
            )
            info["force_magnitude_dispersion"] = rho_forces

        if energy_criterion is not None and force_criterion is not None:
            return energy_criterion | force_criterion
        if energy_criterion is not None:
            return energy_criterion
        return force_criterion


class RandomOracle(BasicOracle):
    """Oracle that selects conformations at random, ignoring the model.

    ``step_dist`` picks the rule:

    * ``"reservoir"`` (legacy): flag step *t* with probability 1/(t+1). Because a
      flag terminates the trajectory this is NOT reservoir sampling -- the
      selection step follows P(t) = 1/(t(t+1)), i.e. half the trajectories are
      flagged on step 1, which the train wrapper discards without DFT.
    * ``"power"``: when a trajectory starts, draw its target step
      s ~ P(s) ∝ (s-1)^-alpha on [min_step, max_step] and flag the conformation
      once the optimization reaches s. If the optimization converges earlier,
      nothing is selected from that trajectory. alpha=1 (log-uniform in s-1) fits
      the pooled selection-step histogram of the uncertainty-driven prod5k runs
      (TV 0.10: quantiles 3/7/18/33 vs 2/7/20/35); alpha=0 is uniform.
    """

    def __init__(
        self,
        model=None,
        step_dist: str = "reservoir",
        alpha: float = 1.0,
        min_step: int = 2,
        max_step: int = 50,
        seed: int | None = None,
        verbose: bool = False,
    ):
        super().__init__(model=None)
        assert step_dist in ("reservoir", "power"), f"Unknown step_dist {step_dist!r}"
        assert 1 < min_step <= max_step, "min_step must be > 1: step-1 flags are discarded"
        self.step_dist = step_dist
        self.verbose = verbose
        # Offset by rank so DDP ranks do not draw identical target sequences.
        if seed is not None:
            seed += int(os.environ.get("RANK", 0))
        self.rng = np.random.default_rng(seed)
        self.support = np.arange(min_step, max_step + 1)
        weights = (self.support - 1.0) ** -alpha
        self.step_probs = weights / weights.sum()
        self.target_steps = np.zeros(0, dtype=int)

    def calculate_energy_forces(self, molecules, indices=None):
        return None, None

    def _draw_targets(self, n):
        return self.rng.choice(self.support, size=n, p=self.step_probs)

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        info = kwargs.get("info", {})
        steps = np.asarray(
            info.get("env_steps", [0] * len(previous_molecules)), dtype=int
        )
        if self.step_dist == "reservoir":
            probs = 1.0 / (steps + 1)
            flags = self.rng.uniform(size=len(probs)) < probs
        else:
            # A different slot count means a different env (eval vs train);
            # every env is reset before use, so a full redraw loses nothing.
            if len(self.target_steps) != len(steps):
                self.target_steps = self._draw_targets(len(steps))
            new_traj = steps == 1
            self.target_steps[new_traj] = self._draw_targets(int(new_traj.sum()))
            flags = steps == self.target_steps
        if self.verbose:
            print(f"random oracle steps: {steps}")
            print(f"random oracle flags: {flags}")
        return flags

    def load(self, filename, device=None):
        return None

    def save(self, filename):
        return None


class DatasetOracle(BasicOracle):
    def __init__(self, model=None, verbose: bool = False):
        super().__init__(model=None)
        self.verbose = verbose

    def calculate_energy_forces(self, molecules, indices=None):
        return None, None

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        return np.ones(len(molecules), dtype=bool)

    def load(self, filename, device=None):
        return None

    def save(self, filename):
        return None
