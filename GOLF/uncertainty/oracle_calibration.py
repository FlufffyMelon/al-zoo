from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import torch
import torch.distributed as dist
from typing import Callable

from omegaconf import DictConfig

from GOLF.env import OptimizationWrapper
from GOLF.utils import recollate_batch
from GOLF.uncertainty.thresholding import (
    ThresholdStrategy,
    StepDependentQuantileThreshold,
)


@contextmanager
def calibration_mode(env: OptimizationWrapper):
    """Context manager to temporarily set env to calibration mode."""
    original_mode = env.mode
    env.mode = "calibration"
    try:
        yield
    finally:
        env.mode = original_mode


def calibrate_threshold_strategy(
    policy,
    actor,
    surrogate_oracle,
    env: OptimizationWrapper,
    threshold_strategy: ThresholdStrategy,
    score_fn: Callable,
    num_episodes: int = 100,
) -> tuple[ThresholdStrategy, dict]:
    """Collect calibration episodes and fit a ``ThresholdStrategy``.

    ``score_fn`` is called as::

        scores = score_fn(
            online_forces, oracle_forces, batch_indices,
            online_energy, oracle_energy, n_atoms,
        )

    and must return a 1-D numpy array of per-molecule scores.

    If ``score_fn`` is ``None``, this function uses ``surrogate_oracle.score_batch``.

    Collects ``(score, step, trajectory_id)`` for every state visited
    during the calibration episodes, then calls
    ``threshold_strategy.fit(scores, steps, trajectory_ids)``.
    Fitting runs on rank 0 and the fitted state is then broadcast to all ranks.
    """
    ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if ddp else 0
    world_size = dist.get_world_size() if ddp else 1

    episodes_per_rank = int(math.ceil(num_episodes / world_size))

    actor.eval()

    all_scores: list[float] = []
    all_steps: list[int] = []
    all_traj_ids: list[int] = []

    with calibration_mode(env):
        state = env.reset()
        policy.reset(state)

        current_steps = np.zeros(env.n_parallel, dtype=int)
        current_traj_id = np.arange(env.n_parallel, dtype=int)
        next_traj_id = int(env.n_parallel)
        episodes_done = 0

        while episodes_done < episodes_per_rank:
            result = policy.select_action(actor)
            action = result["action"]
            forces = result["forces"]
            energy = result["energy"]
            lbfgs_dones = result["done"]
            is_finite = result["is_finite_action"]

            non_finite_mask = ~is_finite
            finite_mask = torch.where(non_finite_mask[state.batch], 0.0, 1.0)[:, None]
            action = action * finite_mask

            molecules = [mol.clone() for mol in env.molecules]
            oracle_energy, oracle_forces, batch_indices = (
                surrogate_oracle.calculate_energy_forces(molecules)
            )
            n_atoms = torch.tensor(
                [mol.num_nodes for mol in molecules], dtype=torch.long
            )

            scores = score_fn(
                forces,
                oracle_forces,
                batch_indices,
                energy,
                oracle_energy,
                n_atoms,
            )
            scores = np.asarray(scores, dtype=float).ravel()

            for i in range(env.n_parallel):
                all_scores.append(float(scores[i]))
                all_steps.append(int(current_steps[i]))
                all_traj_ids.append(int(current_traj_id[i]))

            current_steps += 1

            _, _, dones, _ = env.step(
                {"action": action, "forces": forces, "energy": energy},
                surrogate_oracle=None,
                genuine_oracle=None,
                optimization_converged=lbfgs_dones.numpy() | non_finite_mask.numpy(),
            )

            done_indices = [i for i, d in enumerate(dones) if d]
            if done_indices:
                episodes_done += len(done_indices)
                for i in done_indices:
                    current_steps[i] = 0
                    current_traj_id[i] = next_traj_id
                    next_traj_id += 1
                reset_states = env.reset(indices=done_indices)
                state = recollate_batch(state, done_indices, reset_states)
                policy.reset(reset_states, indices=done_indices)

    print(
        f"[calibration][rank {rank}] Collected {len(all_scores)} states "
        f"from {episodes_done} episodes."
    )

    local_scores = np.array(all_scores)
    local_steps = np.array(all_steps)
    local_traj_ids = np.array(all_traj_ids)

    if ddp:
        gathered_scores = [None] * world_size
        gathered_steps = [None] * world_size
        gathered_tids = [None] * world_size
        dist.all_gather_object(gathered_scores, local_scores)
        dist.all_gather_object(gathered_steps, local_steps)
        dist.all_gather_object(gathered_tids, local_traj_ids)
        if rank == 0:
            all_s = np.concatenate(gathered_scores)
            all_st = np.concatenate(gathered_steps)
            all_t = np.concatenate(gathered_tids)
        else:
            all_s, all_st, all_t = None, None, None
    else:
        all_s, all_st, all_t = local_scores, local_steps, local_traj_ids

    if rank == 0:
        threshold_strategy.fit(all_s, all_st, all_t)
        threshold = (
            threshold_strategy.state_dict()["threshold"]
            if not isinstance(threshold_strategy, StepDependentQuantileThreshold)
            else threshold_strategy.state_dict()["bin_thresholds"]
        )
        metrics = {
            "calibration/num_states": int(len(all_s)),
            "calibration/score_mean": float(np.mean(all_s)),
            "calibration/score_std": float(np.std(all_s)),
            "calibration/threshold": threshold,
        }
        print(
            f"[calibration] Fitted {type(threshold_strategy).__name__}: "
            f"{threshold_strategy.state_dict()}"
        )
    else:
        metrics = {}

    if ddp:
        sd = [None]
        if rank == 0:
            sd = [threshold_strategy.state_dict()]
        dist.broadcast_object_list(sd, src=0)
        threshold_strategy.load_state_dict(sd[0])
        md = [metrics]
        dist.broadcast_object_list(md, src=0)
        metrics = md[0]

    return threshold_strategy, metrics


def run_threshold_calibration(
    cfg: DictConfig,
    iteration: int,
    policy,
    actor,
    surrogate_oracle,
    env,
    logger,
    local_rank: int,
    world_size: int,
):
    """Run threshold calibration for a NeuralOracle-based surrogate.

    No-op when calibration is disabled or the oracle is not a NeuralOracle.
    """
    from GOLF.uncertainty.surrogate_oracles import NeuralOracle

    if not cfg.calibration.enabled or not isinstance(surrogate_oracle, NeuralOracle):
        return

    if local_rank == 0:
        print(f"[Iteration {iteration}] Calibrating threshold strategy...")

    _, calib_metrics = calibrate_threshold_strategy(
        policy=policy,
        actor=actor,
        surrogate_oracle=surrogate_oracle,
        env=env,
        threshold_strategy=surrogate_oracle.threshold_strategy,
        score_fn=surrogate_oracle.score_batch,
        num_episodes=cfg.calibration.num_episodes,
    )

    if local_rank == 0:
        ts_state = surrogate_oracle.threshold_strategy.state_dict()
        print(f"[Iteration {iteration}] Threshold strategy: {ts_state}")
        if logger is not None:
            log_dict = dict(calib_metrics)
            log_dict["calibration/threshold_state"] = str(ts_state)
            log_dict["epoch"] = iteration * cfg.num_epochs_per_update
            logger.log(log_dict)

    if world_size > 1:
        dist.barrier()
