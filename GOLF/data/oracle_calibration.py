from __future__ import annotations

import os
import math
from contextlib import contextmanager

import numpy as np
import torch
import torch.distributed as dist
from typing import Callable

from GOLF.env import NeuralOracle, OptimizationWrapper
from GOLF.utils import recollate_batch
from GOLF.data.oracle_criteria import compute_mean_force_cosine_similarity


def _ddp_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@contextmanager
def calibration_mode(env: OptimizationWrapper):
    """Context manager to temporarily set env to calibration mode."""
    original_mode = env.mode
    env.mode = "calibration"
    try:
        yield
    finally:
        env.mode = original_mode


def calibrate_neural_oracle_threshold(
    policy,
    actor,
    neural_oracle: NeuralOracle,
    env: OptimizationWrapper,
    uncertainty_calculator: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
    ],
    num_episodes: int = 100,
    target_quantile: float = 0.95,
    cos_threshold: float = 0.9,
) -> float:
    """Collect episodes, compare neural oracle vs online forces, return threshold.

    Uses the same OptimizationWrapper as training but temporarily switches to
    calibration mode. In calibration mode, no DFT calculations are triggered.

    For each state, computes both mean cosine similarity and max force error norm.
    Only states where mean_cos < cos_threshold participate in the trajectory max
    calculation.

    Returns threshold T such that `target_quantile` fraction of trajectories have
    their max force error norm <= T. This is equivalent to:
        np.quantile([traj_1.max(), ..., traj_N.max()], target_quantile)
    """
    ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if ddp else 0
    world_size = dist.get_world_size() if ddp else 1

    episodes_per_rank = int(math.ceil(num_episodes / world_size))

    actor.eval()

    with calibration_mode(env):
        state = env.reset()
        policy.reset(state)

        # Track running max error for each parallel environment
        running_max = torch.zeros(env.n_parallel)
        trajectory_maxes = []
        episodes_done = 0

        while episodes_done < episodes_per_rank:
            result = policy.select_action(actor)
            action = result["action"]
            forces = result["forces"]
            energy = result["energy"]
            lbfgs_dones = result["done"]
            is_finite = result["is_finite_action"]

            # Zero out non-finite actions
            non_finite_mask = ~is_finite
            finite_mask = torch.where(non_finite_mask[state.batch], 0.0, 1.0)[:, None]
            action = action * finite_mask

            # Evaluate neural oracle on current states
            molecules = [mol.clone() for mol in env.molecules]
            _, neural_forces, batch_indices = neural_oracle.calculate_energy_forces(
                molecules
            )

            # Compute mean cosine similarity and max force error norm for each state
            mean_cos = compute_mean_force_cosine_similarity(
                neural_forces, forces, batch_indices
            )
            uncertainty = uncertainty_calculator(neural_forces, forces, batch_indices)

            # Only update running max for states where cos < cos_threshold
            low_cos_mask = mean_cos < cos_threshold
            for i in range(env.n_parallel):
                if low_cos_mask[i]:
                    running_max[i] = torch.maximum(running_max[i], uncertainty[i].cpu())

            # Step environment (calibration mode - no DFT triggered)
            _, _, dones, _ = env.step(
                {"action": action, "forces": forces, "energy": energy},
                surrogate_oracle=None,
                genuine_oracle=None,
                optimization_converged=lbfgs_dones.numpy() | non_finite_mask.numpy(),
            )

            done_indices = [i for i, d in enumerate(dones) if d]
            if done_indices:
                episodes_done += len(done_indices)
                local_rank = os.environ["LOCAL_RANK"]
                print(f"calibration (rank {local_rank}): {episodes_done}/{episodes_per_rank}")

                # Record trajectory max for completed episodes and reset
                for i in done_indices:
                    trajectory_maxes.append(running_max[i].item())
                    running_max[i] = 0.0
                reset_states = env.reset(indices=done_indices)
                state = recollate_batch(state, done_indices, reset_states)
                policy.reset(reset_states, indices=done_indices)

    print(
        f"[calibration][rank {rank}] Collection done. Total episodes: {episodes_done}"
    )

    # Gather trajectory maxes across ranks
    local_maxes = np.array(trajectory_maxes)

    if ddp:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_maxes)
        if rank == 0:
            all_maxes = np.concatenate(gathered)
    else:
        all_maxes = local_maxes

    # Compute threshold on rank 0
    if rank == 0:
        threshold = float(np.quantile(all_maxes, target_quantile))
        print(
            f"Computed threshold: {threshold:.6f} "
            f"(quantile={target_quantile}, n_trajectories={len(all_maxes)})"
        )
    else:
        threshold = 0.0

    # Broadcast threshold to all ranks
    if ddp:
        thresh_tensor = torch.tensor([threshold], device=_ddp_device())
        dist.broadcast(thresh_tensor, src=0)
        threshold = float(thresh_tensor.item())

    return threshold
