"""Adaptive uncertainty-threshold calibration for MVE-based AL collection.

Before each active-learning cycle, run a short no-DFT pass in calibration mode
to measure the current distribution of the MVE variance signal (force or energy).
Set the DFT-flag threshold to the target quantile of per-trajectory maxima so
the flag-rate stays ~constant as the model grows more confident.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import torch
import torch.distributed as dist

from GOLF.utils import recollate_batch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SIGNAL_TO_INFO_KEY = {
    "force": "force_magnitude_dispersion",
    "energy": "energy_dispersion",
    "epistemic": "epistemic_dispersion",
    "aleatoric": "aleatoric_dispersion",
}


@contextmanager
def calibration_mode(env):
    """Temporarily set env.mode = "calibration", then restore original mode."""
    original_mode = env.mode
    env.mode = "calibration"
    try:
        yield
    finally:
        env.mode = original_mode


def _ddp_device() -> torch.device:
    if dist.is_initialized() and torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Main calibration routine
# ---------------------------------------------------------------------------

def calibrate_threshold(
    policy,
    actor,
    surrogate_oracle,
    env,
    num_episodes: int = 128,
    target_quantile: float = 0.95,
    signal: str = "force",
    cos_threshold=None,
) -> float:
    """Run a no-DFT calibration pass and return the target-quantile threshold.

    Parameters
    ----------
    policy, actor:
        The current policy and actor (neural net) used to drive the env.
    surrogate_oracle:
        MVEOracle instance; its ``should_calculate_dft`` call populates the
        ``info`` dict with the variance signal without submitting DFT tasks.
    env:
        OptimizationWrapper in its normal mode; temporarily switched to
        "calibration" inside this function.
    num_episodes:
        Total episodes to run across all ranks combined.
    target_quantile:
        Quantile of per-trajectory signal maxima used as the new threshold.
    signal:
        Which MVE signal to calibrate: ``"force"`` (default) or ``"energy"``.
    cos_threshold:
        Unused for MVE (no online/oracle force pair available); kept for API
        compatibility. Must be None.

    Returns
    -------
    float
        The calibrated threshold value, broadcast to all ranks.
    """
    if signal not in _SIGNAL_TO_INFO_KEY:
        raise ValueError(f"Unknown signal '{signal}'. Choose from {list(_SIGNAL_TO_INFO_KEY)}")
    info_key = _SIGNAL_TO_INFO_KEY[signal]

    ddp = dist.is_initialized()
    rank = dist.get_rank() if ddp else 0
    world_size = dist.get_world_size() if ddp else 1
    episodes_per_rank = int(math.ceil(num_episodes / world_size))

    actor.eval()

    trajectory_maxes: list[float] = []
    episodes_done = 0

    with calibration_mode(env):
        state = env.reset()
        policy.reset(state)
        running_max = np.zeros(env.n_parallel, dtype=np.float64)

        while episodes_done < episodes_per_rank:
            select_action_result = policy.select_action(actor)
            is_finite_action = select_action_result["is_finite_action"].cpu()
            lbfgs_dones = select_action_result["done"].cpu().numpy()

            # Handle non-finite actions the same way as collect_new_conformations
            non_finite_mask = (~is_finite_action).numpy()
            finite_mask = torch.where(
                (~is_finite_action)[state.batch], 0.0, 1.0
            )[:, None]
            select_action_result["action"] = select_action_result["action"] * finite_mask
            lbfgs_dones = lbfgs_dones | non_finite_mask

            # Step with no genuine oracle — calibration mode suppresses DFT
            _, _, dones, info = env.step(
                select_action_result,
                surrogate_oracle=surrogate_oracle,
                genuine_oracle=None,
                optimization_converged=lbfgs_dones,
            )

            # Update running per-trajectory max from the variance signal.
            # Exclude the first optimization step (env_steps == 1): collection
            # never flags on step 1 (the conformation is discarded without DFT),
            # so including its high initial-geometry variance would inflate the
            # threshold relative to the population collection actually sees.
            if info_key in info and "env_steps" in info:
                signal_values = np.asarray(info[info_key], dtype=np.float64)
                env_steps_arr = np.asarray(info["env_steps"])
                step_mask = env_steps_arr >= 2
                running_max[step_mask] = np.maximum(
                    running_max[step_mask], signal_values[step_mask]
                )

            # Handle completed episodes
            done_indices = [i for i, d in enumerate(dones) if d]
            if done_indices:
                for i in done_indices:
                    trajectory_maxes.append(float(running_max[i]))
                    running_max[i] = 0.0
                episodes_done += len(done_indices)

                if rank == 0 and episodes_done % max(1, episodes_per_rank // 4) < len(done_indices):
                    print(
                        f"[calibrate_threshold] {episodes_done}/{episodes_per_rank} "
                        f"episodes done (rank 0)"
                    )

                reset_states = env.reset(indices=done_indices)
                state = recollate_batch(state, done_indices, reset_states)
                policy.reset(reset_states, indices=done_indices)

    actor.train()

    # -----------------------------------------------------------------------
    # Gather trajectory maxima across ranks and compute quantile on rank 0,
    # then broadcast.
    # -----------------------------------------------------------------------
    local_maxes = np.array(trajectory_maxes, dtype=np.float64)

    if ddp:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_maxes)
        if rank == 0:
            arrays = [a for a in gathered if isinstance(a, np.ndarray) and a.size > 0]
            all_maxes = np.concatenate(arrays) if arrays else np.array([], dtype=np.float64)
        else:
            all_maxes = None
    else:
        all_maxes = local_maxes

    if rank == 0:
        if all_maxes is not None and all_maxes.size > 0:
            threshold = float(np.quantile(all_maxes, target_quantile))
        else:
            # Fallback: return the oracle's current threshold unchanged
            strategy = getattr(surrogate_oracle, signal + "_threshold_strategy", None)
            threshold = float(strategy.threshold) if strategy is not None else 0.0
            print(
                f"[calibrate_threshold] Warning: no episodes completed; "
                f"keeping current threshold {threshold:.3e}"
            )
    else:
        threshold = 0.0

    if ddp:
        t = torch.tensor([threshold], dtype=torch.float64, device=_ddp_device())
        dist.broadcast(t, src=0)
        threshold = float(t.item())

    return threshold


# ---------------------------------------------------------------------------
# Apply calibrated threshold to the surrogate oracle
# ---------------------------------------------------------------------------

def apply_calibrated_threshold(surrogate_oracle, threshold: float, signal: str = "force") -> None:
    """Write *threshold* into the oracle's mutable ThresholdStrategy.

    Parameters
    ----------
    surrogate_oracle:
        MVEOracle (``force``/``energy``) or DeepEvidentialOracle
        (``epistemic``/``aleatoric``) instance with a
        ``{signal}_threshold_strategy`` attribute.
    threshold:
        The calibrated threshold value returned by ``calibrate_threshold``.
    signal:
        One of the keys in ``_SIGNAL_TO_INFO_KEY`` — selects which
        ``{signal}_threshold_strategy`` to update.
    """
    if signal not in _SIGNAL_TO_INFO_KEY:
        raise ValueError(f"Unknown signal '{signal}'. Choose from {list(_SIGNAL_TO_INFO_KEY)}")

    strategy = getattr(surrogate_oracle, f"{signal}_threshold_strategy", None)
    if strategy is None:
        return  # strategy not configured; silently skip
    strategy.threshold = threshold
