import time
from collections import defaultdict
from typing import Optional

import numpy as np
import torch
from GOLF.uncertainty.surrogate_oracles import RdkitOracle
from GOLF.utils import KCAL2HARTREE, recollate_batch


def _delta_to_optimal(state, env, index: int) -> Optional[float]:
    """Energy above this conformation's known optimum, if the dataset has one.

    The molecular LMDBs store an ``optimal_energy`` per conformation, which is
    what "how much of the available energy did the policy recover" is measured
    against. Materials datasets (MPTrj via aselmdb) have no such reference, so
    every metric derived from it is undefined there and is skipped rather than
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
    result = defaultdict(dict)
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

            _, energies, initial_energies, conformation_ids = genuine_oracle.get_data(
                eval=True
            )
            for i, conformation_id in enumerate(conformation_ids):
                # Drop conformations whose DFT calculation failed (did not converge or
                # timed out): discard them entirely rather than counting them as diverged,
                # so a few failed calculations don't zero-out the metrics or waste the
                # conformations that did converge.
                if energies[i] is None:
                    continue
                # Handle unsuccessful optimizations (energy increased instead of decreased)
                # None when the dataset carries no optimal_energy; the metrics
                # that divide by it are then undefined and simply not reported.
                delta_to_optimal = result[conformation_id].get(
                    "delta_initial_optimal_dft_energy"
                )
                if energies[i] > initial_energies[i]:
                    result[conformation_id]["optimization_diverged"] = True
                    result[conformation_id]["delta_initial_final_dft_energy"] = 0.0
                    if delta_to_optimal is not None:
                        result[conformation_id]["dft_pct_of_minimized_energy"] = 0.0
                        result[conformation_id]["delta_final_optimal_dft_energy"] = (
                            delta_to_optimal
                        )
                    if isinstance(surrogate_oracle, RdkitOracle):
                        result[conformation_id]["rdkit_pct_of_minimized_energy"] = 0.0
                else:
                    result[conformation_id]["optimization_diverged"] = False
                    result[conformation_id]["delta_initial_final_dft_energy"] = (
                        initial_energies[i] - energies[i]
                    )
                    if delta_to_optimal is not None:
                        result[conformation_id]["dft_pct_of_minimized_energy"] = (
                            result[conformation_id]["delta_initial_final_dft_energy"]
                            / delta_to_optimal
                        ) * 100
                        # The difference between the optimal energy and the final energy
                        result[conformation_id]["delta_final_optimal_dft_energy"] = (
                            delta_to_optimal
                            - result[conformation_id]["delta_initial_final_dft_energy"]
                        )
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
    # energy -- and note the threshold is in Hartree, so this metric belongs to
    # the molecular pipeline.
    with_optimal = [v for v in result.values() if "delta_final_optimal_dft_energy" in v]
    if with_optimal:
        final_results["eval/pct_successes"] = (
            float(
                sum(v["delta_final_optimal_dft_energy"] < KCAL2HARTREE for v in with_optimal)
            )
            / len(with_optimal)
            * 100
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
