import time
from collections import defaultdict
from typing import Optional

import numpy as np
import torch
from GOLF.env.ase_lmdb_env import AseLmdbMixin
from GOLF.uncertainty.surrogate_oracles import RdkitOracle
from GOLF.utils import (
    EV_PER_ATOM_SUCCESS_THRESHOLD,
    EV_PER_ATOM_THERMAL_THRESHOLD,
    KCAL2HARTREE,
    has_optimisation_headroom,
    recollate_batch,
)

# The success thresholds live in GOLF/utils/evaluation_utils.py, next to the
# training-side stats that score the same thing, with the reasoning for the
# per-atom rule and the two scales.


def _pct_within(result, natoms_by_id, threshold_ev_per_atom) -> Optional[float]:
    """Percent of optimisations landing within a per-atom threshold of the optimum.

    A diverged optimisation counts as a failure whatever its final distance
    reads. On divergence the caller records the *initial* distance to the
    optimum, on the convention that the run may as well have stayed where it
    started -- and for MPTrj that is usually ~0, because the frame already sits
    at its relaxed structure (median 1 meV/atom away). Scoring that as a success
    would report "the dataset frame was already relaxed" rather than anything the
    policy did: it is what made a batch read 87.8% diverged and 63.4% successful
    at the same time.

    None when nothing can be judged -- no conformation reached a DFT result with
    both an optimal energy and a known atom count.
    """
    verdicts = [
        (not metrics.get("optimization_diverged", False))
        and metrics["delta_final_optimal_dft_energy"] / natoms_by_id[conformation_id]
        < threshold_ev_per_atom
        for conformation_id, metrics in result.items()
        if "delta_final_optimal_dft_energy" in metrics
        and natoms_by_id.get(conformation_id)
        # Only frames with something to recover: one starting at or below its
        # reference would score a success for standing still.
        and has_optimisation_headroom(
            metrics.get("delta_initial_optimal_dft_energy"),
            natoms_by_id[conformation_id],
            "ev",
        )
    ]
    if not verdicts:
        return None
    return float(sum(verdicts)) / len(verdicts) * 100


def _is_ev_pipeline(env) -> bool:
    """Materials envs (MPTrj via aselmdb) are eV; the molecular ones are Hartree.

    Keyed on the env class rather than a config flag because the unit is a
    property of the dataset the env wraps, and the two pipelines share almost
    everything else.
    """
    return isinstance(env, AseLmdbMixin) or isinstance(
        getattr(env, "env", None), AseLmdbMixin
    )


def _delta_to_optimal(state, env, index: int) -> Optional[float]:
    """Energy above this conformation's known optimum, if the dataset has one.

    The molecular LMDBs store an ``optimal_energy`` per conformation, which is
    what "how much of the available energy did the policy recover" is measured
    against. For materials it is the relaxed structure's energy, which reaches
    the env as ``final_energy`` on the aselmdb row (see
    scripts/utils/add_final_energies.py). A dataset that carries neither leaves
    every metric derived from it undefined, and those are skipped rather than
    crashing the evaluation.
    """
    optimal_energy = getattr(env, "optimal_energy", None)
    if optimal_energy is None or optimal_energy[index] is None:
        return None
    return (state.energy[index] - optimal_energy[index]).item()


def evaluate_during_training(
    policy,
    actor,
    env,
    surrogate_oracle,
    genuine_oracle,
    eval_episodes: Optional[int] = None,
):
    """Evaluate policy with DFT oracle.

    This function evaluates a policy by running it for a specified number of episodes,
    calculating energy improvements using both surrogate oracles (like RDKit) and
    a genuine DFT oracle.

    Args:
        policy: The policy to evaluate
        actor: The actor network used by the policy
        env: The environment with both surrogate and DFT oracles
        eval_episodes: Number of optimizations to evaluate

    Returns:
        Dictionary of evaluation metrics including energy improvements and success rates
    """
    evaluation_start = time.perf_counter()
    ev_pipeline = _is_ev_pipeline(env)
    result = defaultdict(dict)
    # Kept beside `result` rather than inside it: everything in `result` is
    # averaged into the reported metrics at the end, and an "eval/natoms" mean
    # is not a metric anyone asked for.
    natoms_by_id = {}
    if eval_episodes is None:
        eval_episodes = env.dft_queue_size
    else:
        if eval_episodes != env.dft_queue_size:
            print(
                f"eval_episodes ({eval_episodes}) does not match "
                f"dft_queue_size ({env.dft_queue_size})."
                "Setting dft_queue_size to eval_episodes."
            )
            env.dft_queue_size = eval_episodes

    # Initialize environment and policy
    state = env.reset()
    policy.reset(state)
    actor.eval()

    # Calculate optimal delta energy DFT for initial states
    for i in range(state.num_graphs):
        conformation_id = env.conformation_ids[i]
        delta = _delta_to_optimal(state, env, i)
        if delta is not None:
            result[conformation_id]["delta_initial_optimal_dft_energy"] = delta
        result[conformation_id]["delta_initial_final_surrogate_energy"] = 0

    # Calculate optimal RDKit energy deltas if using RDKit oracle
    # if isinstance(surrogate_oracle, RdkitOracle):
    #     initial_energy_rdkit = surrogate_oracle.energies
    #     optimal_energy_rdkit, _ = surrogate_oracle.calculate_energies_forces(
    #         max_its=5000
    #     )
    #     for i in range(state.num_graphs):
    #         conformation_id = env.conformation_ids[i]
    #         result[conformation_id]["delta_initial_optimal_surrogate_energy"] = (
    #             initial_energy_rdkit[i] - optimal_energy_rdkit[i]
    #         ).item()

    while True:
        episode_timesteps = env.get_env_step()

        select_action_result = policy.select_action(actor)

        # actions = select_action_result["action"]
        is_finite_action = select_action_result["is_finite_action"].cpu()
        lbfgs_dones = select_action_result["done"].cpu().numpy()

        # Handle non-finite actions by zeroing them out
        non_finite_action_mask = (~is_finite_action).numpy()
        if non_finite_action_mask.any():
            print(
                f"Warning: Detected {non_finite_action_mask.sum().item()} non-finite actions"
            )
        finite_action_mask = torch.where((~is_finite_action)[state.batch], 0.0, 1.0)[
            :, None
        ]
        select_action_result["action"] *= finite_action_mask
        lbfgs_dones = lbfgs_dones | non_finite_action_mask

        # Step the environment
        _, energy_delta, dones, info = env.step(
            select_action_result,
            surrogate_oracle=surrogate_oracle,
            genuine_oracle=genuine_oracle,
            optimization_converged=lbfgs_dones,
        )

        # Update surrogate oracle delta energy for each conformation
        for i in range(state.num_graphs):
            result[env.conformation_ids[i]]["delta_initial_final_surrogate_energy"] += (
                energy_delta[i]
            )

        # Handle finished episodes
        done_indices = [i for i, done in enumerate(dones) if done]
        if done_indices:
            # Record episode lengths for finished episodes
            for i in done_indices:
                conformation_id = env.conformation_ids[i]
                result[conformation_id]["episode_len"] = episode_timesteps[i]
                # print(
                #     f"conformation_id: {conformation_id}, episode_len: {episode_timesteps[i]}"
                # )

            # Reset environment for completed episodes
            reset_states = env.reset(indices=done_indices)
            state = recollate_batch(state, done_indices, reset_states)
            policy.reset(reset_states, indices=done_indices)

            # Initialize metrics for new episodes
            for i in done_indices:
                conformation_id = env.conformation_ids[i]

                # Calculate new optimal delta energies
                delta = _delta_to_optimal(state, env, i)
                if delta is not None:
                    result[conformation_id]["delta_initial_optimal_dft_energy"] = delta
                result[conformation_id]["delta_initial_final_surrogate_energy"] = 0

                # Calculate RDKit energies if applicable
                # if isinstance(surrogate_oracle, RdkitOracle):
                #     initial_energy_rdkit = surrogate_oracle.energies
                #     optimal_energy_rdkit, _ = (
                #         surrogate_oracle.calculate_energies_forces(max_its=5000)
                #     )
                #     result[conformation_id][
                #         "delta_initial_optimal_surrogate_energy"
                #     ] = (initial_energy_rdkit[i] - optimal_energy_rdkit[i]).item()

        # Process DFT results when available
        if info["task_queue_full_flag"]:
            print("Getting data from DFT server")
            # Calculate and print mean episode length
            episode_lengths = [
                v["episode_len"] for k, v in result.items() if "episode_len" in v
            ]
            if episode_lengths:
                mean_episode_len = sum(episode_lengths) / len(episode_lengths)
                print(f"Mean episode length: {mean_episode_len:.2f}")

            # The observations come back alongside the energies, so the atom
            # count used to normalise a delta is read off the same object that
            # produced it rather than looked up again and risked going stale.
            observations, energies, initial_energies, conformation_ids = (
                genuine_oracle.get_data(eval=True)
            )
            for i, conformation_id in enumerate(conformation_ids):
                # Drop conformations whose DFT calculation failed (did not converge or
                # timed out): discard them entirely rather than counting them as diverged,
                # so a few failed calculations don't zero-out the metrics or waste the
                # conformations that did converge.
                if energies[i] is None:
                    continue
                natoms_by_id[conformation_id] = int(observations[i].pos.shape[0])
                # Handle unsuccessful optimizations (energy increased instead of
                # decreased). This compares the oracle's energy for the final
                # geometry against the dataset's label for the initial one, so it
                # is only meaningful while the two are the same level of theory.
                # For materials that took fixing the PAW release the oracle runs
                # (see the Oracle settings notes): with the wrong one the two
                # differed by up to 0.35 eV/atom and this metric largely measured
                # that instead of the policy. Both sides are referenced with the
                # same per-element table, so the scales match as well.
                #
                # None when the dataset carries no optimal_energy; the metrics
                # that divide by it are then undefined and simply not reported.
                delta_to_optimal = result[conformation_id].get(
                    "delta_initial_optimal_dft_energy"
                )
                # The ratio below divides by this gap, which for a materials frame
                # can be zero or negative; the differences are fine either way.
                headroom = has_optimisation_headroom(
                    delta_to_optimal,
                    natoms_by_id.get(conformation_id),
                    "ev" if ev_pipeline else "hartree",
                )
                if energies[i] > initial_energies[i]:
                    result[conformation_id]["optimization_diverged"] = True
                    result[conformation_id]["delta_initial_final_dft_energy"] = 0.0
                    if delta_to_optimal is not None:
                        result[conformation_id]["delta_final_optimal_dft_energy"] = (
                            delta_to_optimal
                        )
                    if headroom:
                        result[conformation_id]["dft_pct_of_minimized_energy"] = 0.0
                    if isinstance(surrogate_oracle, RdkitOracle):
                        result[conformation_id]["rdkit_pct_of_minimized_energy"] = 0.0
                else:
                    result[conformation_id]["optimization_diverged"] = False
                    result[conformation_id]["delta_initial_final_dft_energy"] = (
                        initial_energies[i] - energies[i]
                    )
                    if delta_to_optimal is not None:
                        # The difference between the optimal energy and the final energy
                        result[conformation_id]["delta_final_optimal_dft_energy"] = (
                            delta_to_optimal
                            - result[conformation_id]["delta_initial_final_dft_energy"]
                        )
                    if headroom:
                        result[conformation_id]["dft_pct_of_minimized_energy"] = (
                            result[conformation_id]["delta_initial_final_dft_energy"]
                            / delta_to_optimal
                        ) * 100
                    # if isinstance(surrogate_oracle, RdkitOracle):
                    #     result[conformation_id]["rdkit_pct_of_minimized_energy"] = (
                    #         result[conformation_id][
                    #             "delta_initial_final_surrogate_energy"
                    #         ]
                    #         / result[conformation_id][
                    #             "delta_initial_optimal_surrogate_energy"
                    #         ]
                    #     ) * 100

            break

    # Reset task queue full flag
    env.task_queue_full_flag = False

    # Post-processing: filter and aggregate results
    final_results = {}
    result = {k: v for k, v in result.items() if "optimization_diverged" in v}

    # Percentages are taken over the conformations that produced a valid DFT result,
    # not the full eval_episodes count, since failed/timed-out conformations were
    # dropped above. Expose how many were actually evaluated so the drop is visible.
    n_evaluated = len(result)
    final_results["eval/n_evaluated"] = n_evaluated

    # Handle unsuccessful optimizations (energy increased instead of decreased)
    unsuccessful_ids = [k for k, v in result.items() if v["optimization_diverged"]]
    final_results["eval/pct_diverged"] = (
        float(len(unsuccessful_ids)) / n_evaluated * 100 if n_evaluated else 0.0
    )

    # Count successful optimizations (where final energy is within 1 kcal/mol of
    # the optimal energy). Only defined when the dataset supplies an optimal
    # energy: the molecular LMDBs always do, an aselmdb only once
    # scripts/utils/add_final_energies.py has added `final_energy` to it.
    if _is_ev_pipeline(env):
        # Materials: both bars are per atom, for the reasons above. Anything
        # whose atom count never arrived is left out rather than scored against
        # a threshold it cannot be compared with.
        for name, threshold in (
            ("eval/pct_successes", EV_PER_ATOM_SUCCESS_THRESHOLD),
            ("eval/pct_successes_thermal", EV_PER_ATOM_THERMAL_THRESHOLD),
        ):
            pct = _pct_within(result, natoms_by_id, threshold)
            if pct is not None:
                final_results[name] = pct
    else:
        # Molecular: 1 kcal/mol for the whole system. No thermal counterpart --
        # per-atom is not how this pipeline's accuracy is quoted.
        deltas = [
            v["delta_final_optimal_dft_energy"]
            for v in result.values()
            if "delta_final_optimal_dft_energy" in v
        ]
        if deltas:
            final_results["eval/pct_successes"] = (
                float(sum(d < KCAL2HARTREE for d in deltas)) / len(deltas) * 100
            )

    # Get all metric keys from the first item (all results should have the same keys).
    # Skip aggregation entirely when no conformation produced a valid DFT result
    # (e.g. every eval calculation timed out) so we don't crash on an empty result set.
    if result:
        metric_keys = next(iter(result.values())).keys()
        for metric in metric_keys:
            if metric in ["optimization_diverged", "delta_initial_optimal_dft_energy"]:
                continue
            values = [
                result_dict[metric]
                for result_dict in result.values()
                if metric in result_dict
            ]
            if values:
                final_results["eval/" + metric + "(mean)"] = np.mean(values).item()
                final_results["eval/" + metric + "(std)"] = np.std(values).item()
    evaluation_time = time.perf_counter() - evaluation_start
    final_results["eval/time"] = evaluation_time
    actor.train()
    return final_results
