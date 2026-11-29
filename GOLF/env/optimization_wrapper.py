from collections import Counter

import numpy as np
from .basic_env import BasicEnv


class OptimizationWrapper(BasicEnv):
    def __init__(
        self,
        db_path: str,
        n_parallel: int = 1,
        timelimit: int = 10,
        energy_scale: float = 1.0,
        force_scale: float = 1.0,
        shuffle: bool = False,
        dft_queue_size: int = 10,
        mode: str = "train",
        max_num_negative_rewards: int = 1,
        verbose: bool = True,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        max_picks_per_molecule: int | None = None,
    ):
        super().__init__(
            db_path=db_path,
            n_parallel=n_parallel,
            timelimit=timelimit,
            energy_scale=energy_scale,
            force_scale=force_scale,
            shuffle=shuffle,
            rank=rank,
            world_size=world_size,
            seed=seed,
        )
        self.dft_queue_size = dft_queue_size
        self.task_queue_full_flag = False
        self.max_num_negative_rewards = max_num_negative_rewards
        self.negative_rewards_counter = np.zeros(self.n_parallel)
        self.verbose = verbose
        # Cap on DFT picks per molecule (keyed by SMILES) over the whole run.
        # Uncertainty acquisition re-picks the molecules it is unsure about:
        # 32% of the MVE prod5k buffer was the same molecule again vs 4% for
        # random. A capped molecule is simply not flagged, so its trajectory
        # keeps going instead of being cut without a DFT call. Counted per rank.
        self.max_picks_per_molecule = max_picks_per_molecule
        self.picks_per_molecule = Counter()

        assert mode in ["train", "eval", "calibration"], "Unknown mode!"
        self.mode = mode

        # Local per-rank capacity: divide total capacity across ranks (distribute remainder to lowest ranks)
        base_capacity = self.dft_queue_size // max(1, self.world_size)
        remainder = self.dft_queue_size % max(1, self.world_size)
        self.local_dft_capacity = base_capacity + (1 if self.rank < remainder else 0)

    def step(
        self,
        selected_actions,
        surrogate_oracle=None,
        genuine_oracle=None,
        optimization_converged=None,
    ):
        obs, dones, info = super().step(selected_actions)
        dones = np.stack(dones)
        if optimization_converged is not None:
            dones = optimization_converged | dones
        info["converged_or_TL_count"] = np.sum(dones)
        info["env_steps"] = self.env_steps.copy()

        dft_calculate_criterion = surrogate_oracle.should_calculate_dft(
            selected_actions,
            previous_molecules=self.previous_molecules,
            molecules=self.molecules,
            smiles=self.smiles,
            info=info,
        )

        if self.max_picks_per_molecule is not None and self.mode == "train":
            capped = np.array([
                self.picks_per_molecule[s] >= self.max_picks_per_molecule
                for s in self.smiles
            ])
            dft_calculate_criterion = np.asarray(dft_calculate_criterion) & ~capped
            info["capped_by_molecule"] = int(capped.sum())

        if self.verbose:
            print(f"Dones: {dones}")

        first_step_dft_mask = None
        if self.mode == "eval":
            should_calculate_dft = dones
        elif self.mode == "train":
            should_calculate_dft = np.zeros(len(self.molecules), dtype=bool)
            self.negative_rewards_counter[dft_calculate_criterion] += 1
            should_calculate_dft[
                self.negative_rewards_counter >= self.max_num_negative_rewards
            ] = True
            # Check if model fails on the first step, do not calculate DFT for such conformations
            first_step_dft_mask = np.where(
                (np.array(self.env_steps) == 1) & should_calculate_dft
            )[0]
            should_calculate_dft[first_step_dft_mask] = False
            dones[
                self.negative_rewards_counter >= self.max_num_negative_rewards
            ] = True
        elif self.mode == "calibration":
            # No DFT submissions during calibration; trajectories still terminate
            # via optimization_converged|TL so episodes complete normally.
            should_calculate_dft = np.zeros(len(self.molecules), dtype=bool)

        if self.verbose:
            print(f"Should calculate DFT: {should_calculate_dft}")

        if np.any(should_calculate_dft):
            # Local capacity-based submission (no distributed sync each step).
            available_local = max(
                0, self.local_dft_capacity - len(genuine_oracle.tasks)
            )
            candidates = np.where(should_calculate_dft)[0]
            if self.max_picks_per_molecule is not None:
                # two conformers of one molecule can be flagged in the same step;
                # the pre-step cap check above cannot see that, so admit in order
                admitted = []
                for i in candidates:
                    if self.picks_per_molecule[self.smiles[i]] < self.max_picks_per_molecule:
                        self.picks_per_molecule[self.smiles[i]] += 1
                        admitted.append(i)
                    if len(admitted) == available_local:
                        break
                candidates = np.array(admitted, dtype=int)
            dft_calc_indices = candidates[:available_local]
            info["should_calculate_dft"] = should_calculate_dft
            if len(dft_calc_indices) > 0:
                genuine_oracle.submit_tasks(
                    previous_molecules=self.previous_molecules,
                    conformation_ids=self.conformation_ids,
                    initial_energies=[mol.energy.item() for mol in self.molecules],
                    env_steps=self.env_steps,
                    indices=dft_calc_indices,
                )
                print(
                    f"dft queue (rank {self.rank}): {len(genuine_oracle.tasks)}/{self.local_dft_capacity}"
                )
                if self.verbose:
                    print(f"Submitting DFT tasks for indices: {dft_calc_indices}")

        # Local fullness condition; collect_new_conformations will barrier when all ranks report full.
        if genuine_oracle is not None:
            oracle_flag = getattr(genuine_oracle, "task_queue_full_flag", False)
            tasks_full = len(genuine_oracle.tasks) >= self.local_dft_capacity
            info["task_queue_full_flag"] = tasks_full or oracle_flag
        else:
            info["task_queue_full_flag"] = False

        return obs, self.current_delta_energy, dones, info

    def reset(self, indices=None):
        if indices is None:
            indices = np.arange(self.n_parallel)
        obs = super().reset(env_indices=indices)
        self.negative_rewards_counter[indices] = 0

        return obs
