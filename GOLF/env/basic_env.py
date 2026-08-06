import zlib
from typing import Optional, Tuple, List
import warnings

import lmdb
import numpy as np
import orjson
import torch
from torch_geometric.data import Batch, Data

ACTION_TRASH = 1.0


class BasicEnv:
    def __init__(
        self,
        db_path: str,
        n_parallel: int = 1,
        timelimit: int = 10,
        energy_scale: float = 1.0,
        force_scale: float = 1.0,
        shuffle: bool = False,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ) -> None:
        """Initialize the Basic Environment.

        Args:
            db_path (str): Path to the LMDB database.
            n_parallel (int, optional): Number of parallel environments. Defaults to 1.
            timelimit (int, optional): Time limit for each episode. Defaults to 10.
            energy_scale (float, optional): Scale factor for energy. Defaults to 1.0.
            force_scale (float, optional): Scale factor for forces. Defaults to 1.0.
            shuffle (bool, optional): Whether to shuffle the initial conformations. Defaults to False.
        """
        self.db_path = db_path
        self._open_db()
        self.n_parallel = n_parallel
        self.TL = timelimit
        self.energy_scale = energy_scale
        self.force_scale = force_scale
        self.shuffle = shuffle
        # Distributed fields
        self.rank = int(rank)
        self.world_size = int(world_size) if world_size is not None else 1
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)
        self.db_len: int = self.get_db_length()
        self.conformation_idx: int = 0
        self.initial_conformations_ids: np.ndarray = np.arange(1, self.db_len + 1)
        if shuffle:
            self.shuffle_conformations()

        self.molecules = [None] * self.n_parallel
        self.previous_molecules = [None] * self.n_parallel
        self.smiles: List[Optional[str]] = [None] * self.n_parallel
        self.energy: List[Optional[float]] = [None] * self.n_parallel
        self.initial_surrogate_energy: List[Optional[float]] = [None] * self.n_parallel
        self.current_delta_energy: List[Optional[float]] = [None] * self.n_parallel
        self.optimal_energy: List[Optional[float]] = [None] * self.n_parallel
        self.env_steps: List[int] = [0] * self.n_parallel
        self.conformation_ids: List[Optional[int]] = [None] * self.n_parallel
        self.total_num_bad_pairs_before: int = 0
        self.total_num_bad_pairs_after: int = 0

    def _open_db(self) -> None:
        """Open the backing store. Subclasses override to use another format."""
        self.env = lmdb.open(
            self.db_path,
            map_size=1 << 40,  # 1 TB
            subdir=False,
            meminit=False,
            map_async=True,
            readonly=True,
            lock=False,
        )
        self.txn = self.env.begin(write=False)

    def step(
        self, selected_action: dict
    ) -> Tuple[Batch, List[Optional[float]], List[bool], dict]:
        """Take a step in the environment by applying actions.

        Args:
            actions (np.ndarray): Actions to apply to the atoms.

        Returns:
            Tuple containing observations, rewards, dones, and info.
        """
        dones: List[bool] = [False] * self.n_parallel
        info: dict = {}

        # Clone curent state before step
        self.previous_molecules = [mol.clone() for mol in self.molecules]
        # Energy is surrogate oracle energy in previous_molecules
        self.energy = selected_action["energy"].tolist()
        batch_indices = Batch.from_data_list(self.molecules).batch
        for idx in range(self.n_parallel):
            # If first step, set initial surrogate energy
            if self.env_steps[idx] == 0:
                self.initial_surrogate_energy[idx] = self.energy[idx]
            # Set current delta energy
            self.current_delta_energy[idx] = (
                self.initial_surrogate_energy[idx] - self.energy[idx]
            )
            # Update positions by adding actions
            self.molecules[idx].pos += selected_action["action"][batch_indices == idx]
            # Increment environment steps and check for termination
            self.env_steps[idx] += 1
            dones[idx] = self.env_steps[idx] >= self.TL

        # print(f"Step: {self.env_steps}")

        obs_batch = Batch.from_data_list(self.molecules)
        return obs_batch, dones, info

    def reset(
        self,
        env_indices: Optional[np.ndarray] = None,
        lmdb_indices: Optional[np.ndarray] = None,
    ) -> Batch:
        """Reset the molecules in the environment
        Args:
            env_indices: Indices of molecules to reset. Defaults to all molecules.
            lmdb_indices: Specific molecule indices to load. Defaults to sequential sampling.
        """
        if env_indices is None:
            env_indices = np.arange(self.n_parallel)
        n_envs = len(env_indices)
        start_idx = self.conformation_idx
        conf_ids = self.initial_conformations_ids

        if lmdb_indices is not None:
            assert len(env_indices) == len(lmdb_indices), (
                "env_indices and lmdb_indices must have the same length if both are provided"
            )
        else:
            # Distributed, disjoint sampling across ranks: stride over world_size
            # Global linear index for this rank starts at (start_idx * world_size + rank)
            lmdb_indices = []
            for k in range(n_envs):
                global_linear = (start_idx + k) * self.world_size + self.rank
                lmdb_indices.append(conf_ids[global_linear % len(conf_ids)])

        # Advance local start index by the number of local envs
        new_idx = (start_idx + n_envs) % len(conf_ids)
        # Check if we've completed an epoch (conformation_idx wrapped around to beginning)
        if self.shuffle and new_idx < start_idx:
            self.shuffle_conformations()

        self.conformation_idx = new_idx

        results = [
            self.reset_single_env(idx, lmdb_idx)
            for idx, lmdb_idx in zip(env_indices, lmdb_indices)
        ]

        for idx, res in zip(env_indices, results):
            if res is None:
                warnings.warn(
                    f"Environment index {idx} encountered missing molecule ID."
                )
                continue

            self.molecules[idx] = res["obs"].clone()
            self.conformation_ids[idx] = res["conformation_id"]
            self.smiles[idx] = res["smiles"]

            if "optimal_energy" in res:
                self.optimal_energy[idx] = res["optimal_energy"]

            self.env_steps[idx] = 0
            self.energy[idx] = None

        return Batch.from_data_list(
            [self.molecules[idx].clone() for idx in env_indices]
        )

    def reset_single_env(self, idx: int, conformation_id: int) -> Optional[dict]:
        """
        Reset a single environment instance.

        Args:
            idx (int): Index of the environment to reset.
            conformation_id (int): ID of the molecule to load.

        Returns:
            Optional[dict]: Dictionary containing reset data or None if molecule is missing.
        """
        decoded_data = self.get_molecule(int(conformation_id))
        if decoded_data is None:
            return None

        atom_data = {}

        # Create observation
        obs_data = Data(
            z=torch.tensor(decoded_data["numbers"], dtype=torch.long),
            pos=torch.tensor(decoded_data["positions"], dtype=torch.float),
        )
        # fairchem-style models need `natoms`. It has to be a [1] tensor set here
        # rather than derived after batching: with use_pbc_single the backbone
        # indexes the Batch back into per-graph Data, and attributes added to a
        # Batch after collation are not sliceable and get dropped.
        obs_data.natoms = torch.tensor([obs_data.pos.shape[0]], dtype=torch.long)

        # Store the cell with a leading singleton dim so that PyG's per-graph
        # concatenation yields [batch_size, 3, 3] rather than [3 * batch_size, 3],
        # which is what fairchem-style models and radius_graph_pbc expect.
        if decoded_data.get("cell") is not None:
            cell = torch.tensor(decoded_data["cell"], dtype=torch.float)
            # Guard on numel so a dataset storing something other than a 3x3
            # lattice keeps its previous representation instead of raising.
            obs_data.cell = cell.view(1, 3, 3) if cell.numel() == 9 else cell

        if decoded_data.get("pbc") is not None:
            obs_data.pbc = torch.tensor(decoded_data["pbc"], dtype=torch.bool).view(
                1, 3
            )

        # Process energy.
        energy = decoded_data["data"].get("energy") or decoded_data["data"].get(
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
            obs_data.energy = torch.tensor([energy_value], dtype=torch.float)
        else:
            raise ValueError(
                f"Energy for the molecule with ID {idx} is not present in the database!"
            )

        # Process forces.
        forces = decoded_data["data"].get("forces")
        if forces is not None:
            forces = np.array(forces).reshape(-1, 3) * self.force_scale
            obs_data.forces = torch.tensor(forces, dtype=torch.float)
        else:
            raise ValueError(
                f"Forces for the molecule with ID {idx} are not present in the database!"
            )

        # Process Gasteiger charges
        charges = decoded_data["data"].get("charges")
        if charges is not None:
            obs_data.charges = torch.tensor(charges, dtype=torch.float)
        atom_data["obs"] = obs_data
        atom_data["conformation_id"] = int(conformation_id)
        # Materials datasets have no SMILES; only the molecular LMDBs carry it.
        atom_data["smiles"] = decoded_data.get("smiles")

        # Process optimal energy
        optimal_energy = decoded_data["data"].get("optimal_energy")
        if optimal_energy is not None:
            if isinstance(optimal_energy, list):
                optimal_energy_value = optimal_energy[0]
            elif isinstance(optimal_energy, np.ndarray):
                optimal_energy_value = optimal_energy.item()
            else:
                optimal_energy_value = optimal_energy
            atom_data["optimal_energy"] = optimal_energy_value * self.energy_scale

        return atom_data

    def update_timelimit(self, new_timelimit: int) -> None:
        """Update the time limit for the environment.

        Args:
            new_timelimit (int): New time limit value.
        """
        self.TL = new_timelimit

    def update_timesteps(self, new_timesteps):
        self.env_steps = new_timesteps.copy()

    def get_db_length(self) -> int:
        """Retrieve the length of the database.

        Returns:
            int: Number of molecule entries in the database.
        """
        db_length_data = self.txn.get("db_length".encode("ascii"))
        if db_length_data is None:
            warnings.warn(
                "'db_length' missing from the database! The number of entries is used instead."
            )
            return self.env.stat()["entries"]
        db_length = orjson.loads(zlib.decompress(db_length_data))
        return db_length

    def get_env_step(self) -> List[int]:
        """Get the current number of environment steps.

        Returns:
            List[int]: Steps taken in each parallel environment.
        """
        return self.env_steps.copy()

    def get_molecule(self, idx: int) -> Data:
        """Retrieve a molecule from the database by index.

        Args:
            idx (int): Molecule index.

        Raises:
            KeyError: If the molecule ID is missing from the database.

        Returns:
            Data: The retrieved molecule data as a PyG Data object.
        """
        data = self.txn.get(f"{idx}".encode("ascii"))
        if data is None:
            warnings.warn(f"ID {idx} missing from the database!")
            return None
        decoded_data = orjson.loads(zlib.decompress(data))

        return decoded_data

    def get_atoms_num_cumsum(self) -> List[int]:
        """Compute the cumulative sum of the number of atoms across all molecules.

        Returns:
            List[int]: Cumulative number of atoms.
        """
        cumsum = [0]
        for i, atom in enumerate(self.molecules):
            cumsum.append(cumsum[i] + len(atom.get_atomic_numbers()))

        return cumsum

    def seed(self, seed: Optional[int] = None) -> int:
        """Seed the random number generator.

        Args:
            seed (Optional[int], optional): Seed value. If None, a random seed is generated. Defaults to None.

        Returns:
            int: The seed value used.
        """
        if seed is None:
            seed = np.random.randint(0, 1000000)
        np.random.seed(seed)
        return seed

    def shuffle_conformations(self) -> None:
        """Shuffle the initial conformations to be used for the next epoch."""
        self.initial_conformations_ids = self.rng.permutation(
            self.initial_conformations_ids
        )
