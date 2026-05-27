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

        diversity_mode = (
            genuine_oracle is not None
            and hasattr(genuine_oracle, "_candidates")
            and getattr(genuine_oracle, "pool_size", None) is not None
        )

        if self.mode != "calibration":
            if diversity_mode and self.mode == "train":
                # Diversity mode consumes every step-state and ranks by uncertainty
                # later; export scores without threshold gating.
                dft_calculate_criterion = np.ones(len(self.molecules), dtype=bool)
                if hasattr(surrogate_oracle, "get_uncertainty_scores"):
                    info["uncertainty_scores"] = surrogate_oracle.get_uncertainty_scores(
                        selected_actions=selected_actions,
                        previous_molecules=self.previous_molecules,
                    )
            else:
                # Standard thresholded DFT trigger path.
                dft_calculate_criterion = surrogate_oracle.should_calculate_dft(
                    selected_actions,
                    previous_molecules=self.previous_molecules,
                    molecules=self.molecules,
                    smiles=self.smiles,
                    info=info,
                )

        if self.verbose:
            print(f"Dones: {dones}")

        first_step_dft_mask = None
        if self.mode == "eval":
            should_calculate_dft = dones
        elif self.mode == "train":
            if diversity_mode:
                # In diversity mode we accumulate all states for top-N uncertainty
                # filtering before final FPS/DFT.
                should_calculate_dft = np.ones(len(self.molecules), dtype=bool)
                first_step_dft_mask = np.where(
                    (np.array(self.env_steps) == 1) & should_calculate_dft
                )[0]
                should_calculate_dft[first_step_dft_mask] = False
            else:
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
            # Do not calculate DFT for any conformations
            should_calculate_dft = np.zeros(len(self.molecules), dtype=bool)

        if self.verbose:
            print(f"Should calculate DFT: {should_calculate_dft}")

        if np.any(should_calculate_dft):
            # Local capacity-based submission (no distributed sync each step).
            # DiversitySelector keeps self.tasks empty and tracks candidates in
            # self._candidates; use its pool_size for capacity in that case.
            pool_size = getattr(genuine_oracle, "pool_size", None)
            if pool_size is not None and hasattr(genuine_oracle, "_candidates"):
                # Distribute pool evenly across ranks (same logic as local_dft_capacity)
                base = pool_size // max(1, self.world_size)
                rem = pool_size % max(1, self.world_size)
                local_pool = base + (1 if self.rank < rem else 0)
                n_collected = len(genuine_oracle._candidates)
                available_local = max(0, local_pool - n_collected)
            else:
                available_local = max(
                    0, self.local_dft_capacity - len(genuine_oracle.tasks)
                )
            candidates = np.where(should_calculate_dft)[0]
            dft_calc_indices = candidates[:available_local]
            info["should_calculate_dft"] = should_calculate_dft
            if len(dft_calc_indices) > 0:
                uncertainty_scores = info.get("uncertainty_scores", None)
                per_idx_scores = None
                if uncertainty_scores is not None:
                    per_idx_scores = np.asarray(uncertainty_scores, dtype=float)[
                        dft_calc_indices
                    ]
                submit_kwargs = dict(
                    previous_molecules=self.previous_molecules,
                    conformation_ids=self.conformation_ids,
                    initial_energies=[mol.energy.item() for mol in self.molecules],
                    env_steps=self.env_steps,
                    indices=dft_calc_indices,
                )
                if diversity_mode:
                    submit_kwargs["uncertainty_scores"] = per_idx_scores
                genuine_oracle.submit_tasks(**submit_kwargs)
                if pool_size is not None and hasattr(genuine_oracle, "_candidates"):
                    print(
                        f"diversity pool (rank {self.rank}): "
                        f"{len(genuine_oracle._candidates)}/{local_pool}"
                    )
                else:
                    print(
                        f"dft queue (rank {self.rank}): {len(genuine_oracle.tasks)}/{self.local_dft_capacity}"
                    )
                if self.verbose:
                    print(f"Submitting DFT tasks for indices: {dft_calc_indices}")

        # Local fullness condition; collect_new_conformations will barrier when all ranks report full.
        # Also check task_queue_full_flag for oracles like DiversitySelector that
        # signal fullness via that flag rather than via len(tasks).
        if genuine_oracle is not None:
            oracle_flag = getattr(genuine_oracle, "task_queue_full_flag", False)
            tasks_full = len(genuine_oracle.tasks) >= self.local_dft_capacity
            # Safety net: also check local pool fullness for DiversitySelector
            # even if the oracle forgot to set the flag.
            _pool = getattr(genuine_oracle, "pool_size", None)
            if _pool is not None and hasattr(genuine_oracle, "_candidates"):
                _base = _pool // max(1, self.world_size)
                _rem = _pool % max(1, self.world_size)
                _local_pool = _base + (1 if self.rank < _rem else 0)
                pool_full = len(genuine_oracle._candidates) >= _local_pool
            else:
                pool_full = False
            info["task_queue_full_flag"] = tasks_full or oracle_flag or pool_full
        else:
            info["task_queue_full_flag"] = False

        return obs, self.current_delta_energy, dones, info

    def reset(self, indices=None):
        if indices is None:
            indices = np.arange(self.n_parallel)
        obs = super().reset(env_indices=indices)
        self.negative_rewards_counter[indices] = 0

        return obs
