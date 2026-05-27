import numpy as np
import torch
from rdkit.Chem import AddHs, AllChem, Conformer, MolFromSmiles
from torch_geometric.data import Batch
from torch_scatter import scatter
from copy import deepcopy

from GOLF.data.oracle_criteria import (
    compute_mean_force_mse,
    compute_mean_force_cosine_similarity,
    compute_max_force_error_norm,
    compute_mean_force_mag_diff,
)

# RDKit helpers for coordinates, energy and forces
from GOLF.env.xyz2mol import set_coordinates

# from GOLF.utils.openff_utils import get_openff_energy_and_forces, UnsupportedElementError
from hydra.utils import get_method


class BasicOracle:
    def __init__(self, model):
        self.model = model

    def load(self, filename, device):
        self.model.load_state_dict(
            torch.load(f"{filename}_oracle", map_location=f"cuda:{device}")
        )

    def save(self, filename):
        torch.save(self.model.state_dict(), f"{filename}_oracle")


class RdkitOracle(BasicOracle):
    """Oracle that uses classical RDKit force fields to evaluate energy/forces.

    This mirrors the interface of NeuralOracle: it is stateless with respect to
    molecules and computes energies/forces directly from provided conformations.
    """

    def __init__(
        self,
        model,
        forcefield: str = "MMFF",
        minimize_max_its: int = 0,
        verbose: bool = False,
    ):
        # RDKit-based oracle doesn't need a torch model
        super().__init__(model=None)
        assert forcefield in {"MMFF", "UFF"}, "forcefield must be 'MMFF' or 'UFF'"
        self.forcefield = forcefield
        self.minimize_max_its = int(minimize_max_its)
        self.verbose = verbose

    def _make_rdkit_mol(self, smiles, data):
        """Create an RDKit Mol with coordinates from a Data object.

        Expects a valid SMILES string to define topology. Coordinates are taken
        from `data.pos` and number of atoms from `data.z`/`data.num_nodes`.
        """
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
        """Compute energies and forces for the given batch of molecules.

        - molecules: list of torch_geometric Data with `pos` and atom info
        - smiles_list: optional list of SMILES aligned with `molecules`. If not
          provided, will attempt to read `data.smiles` for each item.
        - indices: optional indices of molecules to evaluate; defaults to all.
        Returns (energies: np.ndarray [n], forces: List[np.ndarray per mol]).
        """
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
        """Decide whether to perform DFT based on RDKit energy delta.

        Computes energies for previous and new conformations using the selected
        force field and returns a boolean mask where energy decreased (< 0 delta).
        """
        previous_energy, _ = self.calculate_energy_forces(
            previous_molecules, smiles_list=kwargs["smiles"]
        )
        energy, _ = self.calculate_energy_forces(
            molecules, smiles_list=kwargs["smiles"]
        )
        energy_delta = previous_energy - energy

        if self.verbose:
            print(f"Energy delta (RDKit): {energy_delta}")

        return energy_delta < 0

    # Override persistence to no-op since RDKit oracle has no torch model
    def load(self, filename, device=None):
        return None

    def save(self, filename):
        return None


class OpenFFOracle(BasicOracle):
    """Oracle that uses OpenFF/OpenMM force fields to evaluate energy/forces.

    This mirrors the interface of RdkitOracle: it is stateless with respect to
    molecules and computes energies/forces directly from provided conformations.

    Note: OpenFF 2.0 (Sage) only supports elements: H, C, N, O, F, P, S, Cl, Br, I.
    Molecules with other elements (e.g., Boron) will return NaN energy/forces.
    """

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
        """Compute energies and forces for the given batch of molecules.

        Args:
            molecules: list of torch_geometric Data with `pos` attribute
            smiles_list: list of SMILES strings aligned with `molecules`
            indices: optional indices of molecules to evaluate; defaults to all

        Returns:
            Tuple of (energies: np.ndarray [n], forces: List[np.ndarray per mol])

        Note:
            Molecules with unsupported elements return NaN energy and None forces.
        """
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
            except UnsupportedElementError as e:
                if self.verbose:
                    print(f"OpenFF skipping molecule {idx}: {e}")
                energies[out_i] = np.nan
                forces[out_i] = None
            # except Exception as e:
            #     if self.verbose:
            #         print(f"OpenFF error for molecule {idx}: {e}")
            #     energies[out_i] = np.nan
            #     forces[out_i] = None

        return energies, forces

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        """Decide whether to perform DFT based on OpenFF energy delta.

        Returns a boolean mask where energy decreased (i.e., optimization improved).
        For molecules with unsupported elements, returns True (fallback to DFT).
        """
        previous_energy, _ = self.calculate_energy_forces(
            previous_molecules, smiles_list=kwargs["smiles"]
        )
        energy, _ = self.calculate_energy_forces(
            molecules, smiles_list=kwargs["smiles"]
        )
        energy_delta = previous_energy - energy

        if self.verbose:
            print(f"Energy delta (OpenFF): {energy_delta}")

        # For NaN energies (unsupported elements), default to True (do DFT)
        assert not np.any(np.isnan(energy_delta)), "Energy delta is NaN"

        return energy_delta < 0

    def load(self, filename, device=None):
        return None

    def save(self, filename):
        return None


class NeuralOracle(BasicOracle):
    def __init__(
        self,
        model,
        noise_interpolation_factor,
        tau,
        uncertainty_calculator: str,
        uncertainty_thresh: float,
        baseline_checkpoints=None,
        checkpoint=None,
        remap=True,
        delta_energy_thresh=None,
        mean_force_cos_thresh=None,
        verbose: bool = False,
    ):
        super().__init__(model)

        # Initialize model by copying
        self.model = deepcopy(model)
        self.noise_interpolation_factor = noise_interpolation_factor
        self.baseline_checkpoints = baseline_checkpoints
        self.tau = tau

        # Resolve uncertainty calculator function from path
        self.uncertainty_calculator = get_method(uncertainty_calculator)
        self.uncertainty_calculator_path = uncertainty_calculator
        self.uncertainty_thresh = uncertainty_thresh

        # Optional additional criteria
        self.delta_energy_thresh = delta_energy_thresh
        self.mean_force_cos_thresh = mean_force_cos_thresh

        self.verbose = verbose

        if checkpoint is not None:  # Initialize model by loading checkpoint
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

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        online_forces = selected_actions["forces"]

        # Calculate forces using neural oracle on previous states
        previous_energy, previous_forces, batch_indices = self.calculate_energy_forces(
            previous_molecules
        )

        # Main uncertainty criterion
        uncertainty = self.uncertainty_calculator(
            previous_forces, online_forces, batch_indices
        )
        dft_criterion = uncertainty > self.uncertainty_thresh

        if self.verbose:
            print(f"uncertainty ({self.uncertainty_calculator_path}): {uncertainty}")

        # Optional: cosine similarity gating criterion
        if self.mean_force_cos_thresh is not None:
            mean_force_cos = compute_mean_force_cosine_similarity(
                previous_forces, online_forces, batch_indices
            )
            cos_criterion = mean_force_cos < self.mean_force_cos_thresh
            dft_criterion = dft_criterion & cos_criterion

            if self.verbose:
                print(f"mean_force_cos: {mean_force_cos}")

        # Optional: delta energy criterion
        if self.delta_energy_thresh is not None:
            energy, _, _ = self.calculate_energy_forces(molecules)
            energy_delta = previous_energy - energy
            energy_criterion = energy_delta < -abs(self.delta_energy_thresh)
            dft_criterion = dft_criterion & energy_criterion

            if self.verbose:
                print(f"energy_delta: {energy_delta}")

        if self.verbose:
            print(f"dft_criterion: {dft_criterion}")
            print("-" * 40)

        return dft_criterion

    def initialize_weights(self):
        # Get current model state
        model_state = self.model.state_dict()

        if self.baseline_checkpoints is not None:
            print(
                f"Initializing weights from {len(self.baseline_checkpoints)} checkpoints"
            )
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
            print("Initializing weights with random noise")
            # Use the specified initialization method
            tau = 1 - self.noise_interpolation_factor  # Convert to retention factor

            # Create random weights
            random_state = {k: torch.randn_like(v) for k, v in model_state.items()}

            for key in model_state:
                model_state[key] = (
                    tau * model_state[key] + (1 - tau) * random_state[key]
                )

        # Load the modified state
        self.model.load_state_dict(model_state)

    def update_model(self, new_model):
        for new_param, param in zip(new_model.parameters(), self.model.parameters()):
            param.data.copy_(self.tau * param.data + (1 - self.tau) * new_param.data)


class EnsembleOracle(BasicOracle):
    def __init__(
        self,
        model,
        energy_dispersion_criterion=None,
        force_magnitude_criterion=None,
        verbose: bool = False,
    ):
        super().__init__(model)

        assert (
            energy_dispersion_criterion is not None
            or force_magnitude_criterion is not None
        ), "At least one criterion must be provided"
        self.energy_dispersion_criterion = energy_dispersion_criterion
        self.force_magnitude_criterion = force_magnitude_criterion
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

        n_atoms = torch.tensor([mol.num_nodes for mol in molecules], dtype=torch.long)
        if self.energy_dispersion_criterion is not None:
            energies_std = torch.std(previous_ensemble_energy, dim=0)  # [n_molecules]
            rho_energies = energies_std / torch.sqrt(n_atoms)  # [n_molecules]
            energy_criterion = rho_energies.numpy() > self.energy_dispersion_criterion
            kwargs["info"]["energy_dispersion"] = rho_energies.numpy()

        # Get batch index for each atom
        if self.force_magnitude_criterion is not None:
            batch = torch.repeat_interleave(torch.arange(len(molecules)), n_atoms)
            force_magnitudes = torch.norm(
                forces_ensemble, dim=2
            )  # [n_ensemble, n_atoms_total]
            force_magnitudes_std = torch.std(force_magnitudes, dim=0)  # [n_atoms_total]
            rho_force_magnitudes = scatter(
                force_magnitudes_std, batch, dim=0, reduce="max"
            )
            force_magnitude_criterion = (
                rho_force_magnitudes.numpy() > self.force_magnitude_criterion
            )
            kwargs["info"]["force_magnitude_dispersion"] = rho_force_magnitudes.numpy()

        if (
            self.energy_dispersion_criterion is not None
            and self.force_magnitude_criterion is not None
        ):
            dft_calculate_criterion = energy_criterion | force_magnitude_criterion
        elif (
            self.energy_dispersion_criterion is not None
            and self.force_magnitude_criterion is None
        ):
            dft_calculate_criterion = energy_criterion
        elif (
            self.energy_dispersion_criterion is None
            and self.force_magnitude_criterion is not None
        ):
            dft_calculate_criterion = force_magnitude_criterion
        else:
            dft_calculate_criterion = np.zeros_like(rho_energies.numpy(), dtype=bool)

        return dft_calculate_criterion

    def save(self, filename):
        for i, model in enumerate(self.model.nnp):
            torch.save(model.state_dict(), f"{filename}_oracle_{i + 1}")


class MVEOracle(BasicOracle):
    def __init__(
        self,
        model,
        energy_dispersion_criterion=None,
        force_magnitude_criterion=None,
        verbose: bool = True,
    ):
        super().__init__(model)

        assert (
            energy_dispersion_criterion is not None
            or force_magnitude_criterion is not None
        ), "At least one criterion must be provided"
        self.energy_dispersion_criterion = energy_dispersion_criterion
        self.force_magnitude_criterion = force_magnitude_criterion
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
        previous_energy_variance, previous_forces_variance = (
            self.calculate_energy_forces(previous_molecules)
        )

        n_atoms = torch.tensor([mol.num_nodes for mol in molecules], dtype=torch.long)
        batch = torch.repeat_interleave(torch.arange(len(molecules)), n_atoms)
        if self.energy_dispersion_criterion is not None:
            rho_energies = scatter(previous_energy_variance, batch, dim=0, reduce="max")
            energy_criterion = rho_energies.numpy() > self.energy_dispersion_criterion
            kwargs["info"]["energy_dispersion"] = rho_energies.numpy()

            if self.verbose:
                print(f"rho_energies: {rho_energies.tolist()}")

        # Get batch index for each atom
        if self.force_magnitude_criterion is not None:
            rho_forces = scatter(previous_forces_variance, batch, dim=0, reduce="max")
            forces_criterion = rho_forces.numpy() > self.force_magnitude_criterion
            kwargs["info"]["force_magnitude_dispersion"] = rho_forces.numpy()

            if self.verbose:
                print(f"forces_criterion: {forces_criterion}")

        if (
            self.energy_dispersion_criterion is not None
            and self.force_magnitude_criterion is not None
        ):
            dft_calculate_criterion = energy_criterion | forces_criterion
        elif (
            self.energy_dispersion_criterion is not None
            and self.force_magnitude_criterion is None
        ):
            dft_calculate_criterion = energy_criterion
        elif (
            self.energy_dispersion_criterion is None
            and self.force_magnitude_criterion is not None
        ):
            dft_calculate_criterion = forces_criterion
        else:
            dft_calculate_criterion = np.zeros_like(rho_energies.numpy(), dtype=bool)

        return dft_calculate_criterion


class DatasetOracle(BasicOracle):
    """Surrogate-oracle stub that always requests DFT evaluations."""

    def __init__(self, model=None, verbose: bool = False):
        super().__init__(model=None)
        self.verbose = verbose

    def calculate_energy_forces(self, molecules, indices=None):
        if self.verbose:
            print("DatasetOracle.calculate_energy_forces is a stub.")
        return None, None

    def should_calculate_dft(
        self, selected_actions, previous_molecules, molecules, **kwargs
    ):
        if self.verbose:
            print("DatasetOracle schedules DFT for every conformation.")
        return np.ones(len(molecules), dtype=bool)

    def load(self, filename, device=None):
        return None

    def save(self, filename):
        return None
