import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import Module

from GOLF.env import OptimizationWrapper
from GOLF.logger import Logger
from GOLF.utils import recollate_batch
from GOLF.env.surrogate_oracles import NeuralOracle


def _ddp_device() -> torch.device:
    if dist.is_initialized() and torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


def _gather_and_concat(local_arr: np.ndarray, world_size: int) -> np.ndarray:
    """Gather arrays from all ranks and concatenate on rank 0."""
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local_arr)
    if dist.get_rank() == 0:
        arrays = [a for a in gathered if isinstance(a, np.ndarray) and a.size > 0]
        return np.concatenate(arrays, axis=0) if arrays else np.array([])
    return np.array([])


def collect_new_conformations(
    env: OptimizationWrapper,
    policy: Module,
    actor: Module,
    surrogate_oracle,
    genuine_oracle,
    logger: Logger,
):
    """Collect conformations until task queue is full.

    Each rank runs independently until its local task queue fills,
    then all ranks sync and gather results.
    """
    actor.eval()

    state = env.reset()
    policy.reset(state)

    total_converged_or_TL_count = 0

    ddp = dist.is_initialized()
    world_size = dist.get_world_size() if ddp else 1
    rank = dist.get_rank() if ddp else 0

    # Accumulators for local statistics
    acc_lengths = []
    acc_energy_deltas = []
    acc_done_force_disp = []
    acc_done_energy_disp = []
    acc_criteria_force_disp = []
    acc_criteria_energy_disp = []
    acc_dft_selected_steps = []  # optimization steps for DFT-selected conformations

    local_full = False
    start_time = time.perf_counter()
    while not local_full:
        episode_timesteps = env.get_env_step()

        select_action_result = policy.select_action(actor)
        is_finite_action = select_action_result["is_finite_action"].cpu()
        lbfgs_dones = select_action_result["done"].cpu().numpy()

        # Handle non-finite actions
        non_finite_mask = (~is_finite_action).numpy()
        if non_finite_mask.any() and rank == 0:
            print(f"Warning: Detected {non_finite_mask.sum()} non-finite actions")
        finite_mask = torch.where((~is_finite_action)[state.batch], 0.0, 1.0)[:, None]
        select_action_result["action"] *= finite_mask
        lbfgs_dones = lbfgs_dones | non_finite_mask

        # Step environment
        _, surrogate_delta_energy, dones, info = env.step(
            select_action_result,
            surrogate_oracle=surrogate_oracle,
            genuine_oracle=genuine_oracle,
            optimization_converged=lbfgs_dones,
        )

        if "converged_or_TL_count" in info:
            total_converged_or_TL_count += info["converged_or_TL_count"]

        local_full = bool(info.get("task_queue_full_flag", False))

        # Accumulate stats for completed episodes
        done_indices = [i for i, d in enumerate(dones) if d]
        if done_indices:
            acc_lengths.extend([episode_timesteps[i] + 1 for i in done_indices])
            acc_energy_deltas.extend([surrogate_delta_energy[i] for i in done_indices])

            if "force_magnitude_dispersion" in info:
                acc_done_force_disp.extend(
                    [info["force_magnitude_dispersion"][i] for i in done_indices]
                )
            if "energy_dispersion" in info:
                acc_done_energy_disp.extend(
                    [info["energy_dispersion"][i] for i in done_indices]
                )

        # Accumulate stats for should-calculate-DFT states
        should_calc_mask = info.get("should_calculate_dft", np.array([]))
        if np.any(should_calc_mask):
            sc_indices = np.where(should_calc_mask)[0]
            if "force_magnitude_dispersion" in info:
                acc_criteria_force_disp.extend(
                    [info["force_magnitude_dispersion"][i] for i in sc_indices]
                )
            if "energy_dispersion" in info:
                acc_criteria_energy_disp.extend(
                    [info["energy_dispersion"][i] for i in sc_indices]
                )

        # Accumulate optimization step counts for DFT-selected conformations
        if "dft_selected_env_steps" in info:
            acc_dft_selected_steps.extend(info["dft_selected_env_steps"])

        # Reset completed episodes
        if not local_full and done_indices:
            reset_states = env.reset(indices=done_indices)
            state = recollate_batch(state, done_indices, reset_states)
            policy.reset(reset_states, indices=done_indices)

    # --- Collection complete: sync all ranks ---
    if ddp:
        dist.barrier()

    # Get DFT results
    if rank == 0:
        print("Waiting for DFT data...")
    local_conformations, local_energies, local_initial_energies, _ = (
        genuine_oracle.get_data()
    )
    local_conformations = list(local_conformations)
    local_dft_deltas = (
        np.array(local_initial_energies) - np.array(local_energies)
        if len(local_energies) > 0
        else np.array([])
    )

    # Convert accumulators to arrays
    local_lengths = np.array(acc_lengths) if acc_lengths else np.array([])
    local_energy_deltas = (
        np.array(acc_energy_deltas) if acc_energy_deltas else np.array([])
    )
    local_done_force_disp = (
        np.array(acc_done_force_disp) if acc_done_force_disp else np.array([])
    )
    local_done_energy_disp = (
        np.array(acc_done_energy_disp) if acc_done_energy_disp else np.array([])
    )
    local_criteria_force_disp = (
        np.array(acc_criteria_force_disp) if acc_criteria_force_disp else np.array([])
    )
    local_criteria_energy_disp = (
        np.array(acc_criteria_energy_disp) if acc_criteria_energy_disp else np.array([])
    )
    local_dft_selected_steps = (
        np.array(acc_dft_selected_steps, dtype=np.float64)
        if acc_dft_selected_steps
        else np.array([], dtype=np.float64)
    )

    if ddp:
        # Gather all stats on rank 0
        all_lengths = _gather_and_concat(local_lengths, world_size)
        all_energy_deltas = _gather_and_concat(local_energy_deltas, world_size)
        all_done_force_disp = _gather_and_concat(local_done_force_disp, world_size)
        all_done_energy_disp = _gather_and_concat(local_done_energy_disp, world_size)
        all_criteria_force_disp = _gather_and_concat(
            local_criteria_force_disp, world_size
        )
        all_criteria_energy_disp = _gather_and_concat(
            local_criteria_energy_disp, world_size
        )
        all_dft_deltas = _gather_and_concat(local_dft_deltas, world_size)
        all_dft_selected_steps = _gather_and_concat(local_dft_selected_steps, world_size)

        # Gather conformations
        gathered_confs = [None] * world_size
        dist.all_gather_object(gathered_confs, local_conformations)

        if rank == 0:
            new_conformations = []
            for confs in gathered_confs:
                if isinstance(confs, (list, tuple)):
                    new_conformations.extend(confs)
        else:
            new_conformations = []

        # Print global count
        local_count = torch.tensor([len(local_conformations)], device=_ddp_device())
        dist.all_reduce(local_count, op=dist.ReduceOp.SUM)
        global_count = int(local_count.item())
    else:
        all_lengths = local_lengths
        all_energy_deltas = local_energy_deltas
        all_done_force_disp = local_done_force_disp
        all_done_energy_disp = local_done_energy_disp
        all_criteria_force_disp = local_criteria_force_disp
        all_criteria_energy_disp = local_criteria_energy_disp
        all_dft_deltas = local_dft_deltas
        all_dft_selected_steps = local_dft_selected_steps
        new_conformations = local_conformations
        global_count = len(new_conformations)

    # Log all statistics on rank 0
    if rank == 0:
        for L, dE in zip(all_lengths.tolist(), all_energy_deltas.tolist()):
            logger.update_training_episodes_statistics(L, dE)
        if all_done_force_disp.size > 0 or all_done_energy_disp.size > 0:
            logger.update_dones_variance_statistics(
                all_done_force_disp, all_done_energy_disp
            )
        if all_criteria_force_disp.size > 0 or all_criteria_energy_disp.size > 0:
            logger.update_criteria_variance_statistics(
                all_criteria_force_disp, all_criteria_energy_disp
            )
        if all_dft_deltas.size > 0:
            logger.update_dft_energy_delta_statistics(all_dft_deltas)

        collection_time = time.perf_counter() - start_time
        print(f"Number of conformations collected: {global_count}")
        print(f"Experience collection took {collection_time:.2f} seconds")
        if all_dft_selected_steps.size > 0:
            print(
                f"Avg optimization steps to DFT selection: "
                f"{np.mean(all_dft_selected_steps):.2f}"
            )

    # Compute mean steps-to-DFT on rank 0 (None on other ranks)
    avg_steps_to_dft: float | None = None
    if rank == 0 and all_dft_selected_steps.size > 0:
        avg_steps_to_dft = float(np.mean(all_dft_selected_steps))

    actor.train()
    env.task_queue_full_flag = False

    return (
        (new_conformations if rank == 0 else []),
        total_converged_or_TL_count,
        avg_steps_to_dft,
    )
