"""
Script to collect and save uncertainty metrics from neural-oracle calibration.

The exact metrics are configured through `uncertainty_features` in the YAML
config (required - no defaults). Saves step-level and trajectory-level data
to CSV, JSON, and pickle.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
import torch.distributed as dist

from GOLF.uncertainty.uncertainty_metrics import compute_uncertainty_feature
from GOLF.uncertainty.oracle_calibration import calibration_mode
from GOLF.uncertainty import NeuralOracle
from GOLF.env import OptimizationWrapper
from GOLF.utils import recollate_batch


@dataclass
class StepMetrics:
    """Metrics collected at a single step for a single molecule."""

    episode_idx: int
    step_idx: int
    mol_idx: int
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class TrajectoryMetrics:
    """Aggregated metrics for a complete trajectory."""

    episode_idx: int
    num_steps: int
    running_max: Dict[str, float] = field(default_factory=dict)
    running_min: Dict[str, float] = field(default_factory=dict)
    all_values: Dict[str, List[float]] = field(default_factory=dict)


def _init_trajectory_metrics(
    episode_idx: int, feature_names: List[str]
) -> TrajectoryMetrics:
    traj = TrajectoryMetrics(episode_idx=episode_idx, num_steps=0)
    for name in feature_names:
        traj.running_max[name] = float("-inf")
        traj.running_min[name] = float("inf")
        traj.all_values[name] = []
    return traj


def collect_uncertainty_metrics(
    policy,
    actor,
    neural_oracle: NeuralOracle,
    env: OptimizationWrapper,
    feature_specs: List[Dict[str, Any]],
    num_episodes: int = 100,
    verbose: bool = True,
) -> tuple[List[StepMetrics], List[TrajectoryMetrics]]:
    """Collect uncertainty metrics during calibration episodes."""
    ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if ddp else 0
    world_size = dist.get_world_size() if ddp else 1

    episodes_per_rank = int(math.ceil(num_episodes / world_size))
    feature_names = [spec["output_name"] for spec in feature_specs]

    actor.eval()

    step_metrics_list: List[StepMetrics] = []
    trajectory_metrics_list: List[TrajectoryMetrics] = []

    running_trajectories = [
        _init_trajectory_metrics(i, feature_names) for i in range(env.n_parallel)
    ]
    step_counts = [0] * env.n_parallel
    episodes_done = 0
    global_episode_idx = rank * episodes_per_rank

    with calibration_mode(env):
        state = env.reset()
        policy.reset(state)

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
            _, neural_forces, batch_indices = neural_oracle.calculate_energy_forces(
                molecules
            )

            metric_tensors: Dict[str, torch.Tensor] = {}
            for spec in feature_specs:
                metric_tensors[spec["output_name"]] = compute_uncertainty_feature(
                    feature_name=spec["feature_name"],
                    aggregation=spec["aggregation"],
                    online_forces=forces,
                    oracle_forces=neural_forces,
                    batch_indices=batch_indices,
                    **spec.get("kwargs", {}),
                )

            for i in range(env.n_parallel):
                step_metric_values: Dict[str, float] = {
                    name: (
                        metric_tensors[name][i].item()
                        if name in metric_tensors
                        else float("nan")
                    )
                    for name in feature_names
                }

                step_metrics_list.append(
                    StepMetrics(
                        episode_idx=running_trajectories[i].episode_idx,
                        step_idx=step_counts[i],
                        mol_idx=i,
                        metrics=step_metric_values,
                    )
                )

                traj = running_trajectories[i]
                traj.num_steps += 1
                for name, val in step_metric_values.items():
                    if not math.isnan(val):
                        traj.running_max[name] = max(traj.running_max[name], val)
                        traj.running_min[name] = min(traj.running_min[name], val)
                        traj.all_values[name].append(val)

                step_counts[i] += 1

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
                    trajectory_metrics_list.append(running_trajectories[i])
                    global_episode_idx += 1
                    running_trajectories[i] = _init_trajectory_metrics(
                        global_episode_idx, feature_names
                    )
                    step_counts[i] = 0

                reset_states = env.reset(indices=done_indices)
                state = recollate_batch(state, done_indices, reset_states)
                policy.reset(reset_states, indices=done_indices)

                if verbose and rank == 0:
                    print(
                        f"[calibration] Episodes done: {episodes_done}/{episodes_per_rank}"
                    )

    if verbose:
        print(
            f"[calibration][rank {rank}] Collection done. Total episodes: {episodes_done}"
        )

    return step_metrics_list, trajectory_metrics_list


def gather_metrics_across_ranks(
    step_metrics: List[StepMetrics],
    trajectory_metrics: List[TrajectoryMetrics],
) -> tuple[List[StepMetrics], List[TrajectoryMetrics]]:
    ddp = dist.is_available() and dist.is_initialized()
    if not ddp:
        return step_metrics, trajectory_metrics

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    gathered_steps = [None] * world_size
    dist.all_gather_object(gathered_steps, step_metrics)
    gathered_trajs = [None] * world_size
    dist.all_gather_object(gathered_trajs, trajectory_metrics)

    if rank == 0:
        return (
            [s for rank_steps in gathered_steps for s in rank_steps],
            [t for rank_trajs in gathered_trajs for t in rank_trajs],
        )
    return [], []


def save_metrics(
    step_metrics: List[StepMetrics],
    trajectory_metrics: List[TrajectoryMetrics],
    feature_names: List[str],
    output_dir: str,
    save_csv: bool = True,
    save_json: bool = True,
    save_pickle: bool = True,
) -> dict:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    steps_rows = []
    for s in step_metrics:
        row = {
            "episode_idx": s.episode_idx,
            "step_idx": s.step_idx,
            "mol_idx": s.mol_idx,
        }
        row.update(s.metrics)
        steps_rows.append(row)
    steps_df = pd.DataFrame(steps_rows)

    traj_summary_rows = []
    traj_full_data = []
    for traj in trajectory_metrics:
        row = {"episode_idx": traj.episode_idx, "num_steps": traj.num_steps}
        for name in feature_names:
            row[f"max_{name}"] = traj.running_max.get(name, float("nan"))
            row[f"min_{name}"] = traj.running_min.get(name, float("nan"))
        traj_summary_rows.append(row)
        traj_full_data.append(asdict(traj))
    traj_summary_df = pd.DataFrame(traj_summary_rows)

    summary: dict = {
        "num_episodes": len(trajectory_metrics),
        "num_steps_total": len(step_metrics),
        "mean_steps_per_episode": (
            steps_df.groupby("episode_idx").size().mean() if len(steps_df) > 0 else 0
        ),
        "quantiles": {},
    }
    for quantile in [0.5, 0.8, 0.9, 0.95, 0.97, 0.99]:
        q_key = f"q{int(quantile * 100)}"
        summary["quantiles"][q_key] = {}
        for name in feature_names:
            max_col = f"max_{name}"
            min_col = f"min_{name}"
            if max_col in traj_summary_df.columns and len(traj_summary_df) > 0:
                summary["quantiles"][q_key][max_col] = float(
                    traj_summary_df[max_col].quantile(quantile)
                )
            if min_col in traj_summary_df.columns and len(traj_summary_df) > 0:
                summary["quantiles"][q_key][min_col] = float(
                    traj_summary_df[min_col].quantile(1 - quantile)
                )

    if save_csv:
        steps_df.to_csv(output_path / "step_metrics.csv", index=False)
        traj_summary_df.to_csv(output_path / "trajectory_metrics.csv", index=False)
        print(f"Saved CSV files to {output_path}")

    if save_json:
        with open(output_path / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(output_path / "trajectories_full.json", "w") as f:
            json.dump(traj_full_data, f, indent=2)
        print(f"Saved JSON files to {output_path}")

    if save_pickle:
        with open(output_path / "all_metrics.pkl", "wb") as f:
            pickle.dump(
                {
                    "step_metrics": step_metrics,
                    "trajectory_metrics": trajectory_metrics,
                    "summary": summary,
                },
                f,
            )
        print(f"Saved pickle file to {output_path}")

    return summary


def run_uncertainty_analysis(
    policy,
    actor,
    neural_oracle: NeuralOracle,
    env: OptimizationWrapper,
    output_dir: str,
    feature_specs: List[Dict[str, Any]],
    num_episodes: int = 100,
    verbose: bool = True,
) -> dict:
    ddp = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if ddp else 0
    feature_names = [spec["output_name"] for spec in feature_specs]

    step_metrics, trajectory_metrics = collect_uncertainty_metrics(
        policy=policy,
        actor=actor,
        neural_oracle=neural_oracle,
        env=env,
        feature_specs=feature_specs,
        num_episodes=num_episodes,
        verbose=verbose,
    )
    step_metrics, trajectory_metrics = gather_metrics_across_ranks(
        step_metrics, trajectory_metrics
    )

    if rank == 0:
        summary = save_metrics(
            step_metrics=step_metrics,
            trajectory_metrics=trajectory_metrics,
            feature_names=feature_names,
            output_dir=output_dir,
        )
        if verbose:
            print("\n" + "=" * 60)
            print("UNCERTAINTY ANALYSIS SUMMARY")
            print("=" * 60)
            print(f"Total episodes: {summary['num_episodes']}")
            print(f"Total steps: {summary['num_steps_total']}")
            print(f"Mean steps per episode: {summary['mean_steps_per_episode']:.1f}")
            print("\nQuantile thresholds (97th percentile):")
            for k, v in summary["quantiles"].get("q97", {}).items():
                print(f"  {k}: {v:.6f}")
            print("=" * 60)
        return summary
    return {}


def setup_distributed():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return local_rank, dist.get_world_size()
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    return 0, 1


def main():
    parser = argparse.ArgumentParser(
        description="Collect uncertainty metrics from neural-oracle calibration."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config with uncertainty_features (required).",
    )
    parser.add_argument("--actor-checkpoint", type=str, required=True)
    parser.add_argument("--neural-oracle-checkpoint", type=str, default=None)
    parser.add_argument("--db-path", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="./uncertainty_analysis")
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None)

    args = parser.parse_args()

    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from GOLF.utils import seed_everything

    local_rank, world_size = setup_distributed()

    config_path = Path(args.config).resolve()
    OmegaConf.register_new_resolver("to_int", lambda x: int(x), replace=True)

    with initialize_config_dir(config_dir=str(config_path.parent), version_base="1.2"):
        cfg = compose(config_name=config_path.stem)

    feature_specs_cfg = cfg.get("uncertainty_features", None)
    if feature_specs_cfg is None:
        raise ValueError(
            f"Config '{args.config}' must contain an `uncertainty_features` list."
        )
    feature_specs = OmegaConf.to_container(feature_specs_cfg, resolve=True)

    if args.db_path:
        OmegaConf.update(cfg, "db_path", args.db_path)
    if args.batch_size:
        OmegaConf.update(cfg, "batch_size", args.batch_size)
    if args.seed is not None:
        OmegaConf.update(cfg, "seed", args.seed)

    effective_seed = cfg.get("seed", 42)

    if local_rank == 0:
        print("=" * 60)
        print("UNCERTAINTY ANALYSIS SCRIPT")
        print("=" * 60)
        print(f"Config: {args.config}")
        print(f"Actor checkpoint: {args.actor_checkpoint}")
        print(
            f"Neural oracle checkpoint: {args.neural_oracle_checkpoint or 'Initialized from actor'}"
        )
        print(f"DB path: {cfg.get('db_path', 'N/A')}")
        print(f"Batch size: {cfg.get('batch_size', 64)}")
        print(f"Output directory: {args.output_dir}")
        print(f"Number of episodes: {args.num_episodes}")
        print(f"Seed: {effective_seed}")
        print(f"World size: {world_size}")
        print(
            "Uncertainty features: "
            + ", ".join(s["output_name"] for s in feature_specs)
        )
        print("=" * 60)

    seed_everything(effective_seed)

    actor = instantiate(cfg.actor)
    actor.load(args.actor_checkpoint, remap=cfg.get("remap_baseline", True))
    actor.eval()

    if "surrogate_oracle" in cfg and "checkpoint" in cfg.surrogate_oracle:
        OmegaConf.update(cfg, "surrogate_oracle.checkpoint", None)

    neural_oracle = instantiate(cfg.surrogate_oracle, model=actor)

    if args.neural_oracle_checkpoint:
        remap_oracle = cfg.surrogate_oracle.get("remap", False)
        neural_oracle.model.load(args.neural_oracle_checkpoint, remap=remap_oracle)

    env = instantiate(cfg.wrapper.env, world_size=world_size, rank=local_rank)
    policy = instantiate(cfg.policy.policy)

    if world_size > 1:
        dist.barrier()

    run_uncertainty_analysis(
        policy=policy,
        actor=actor,
        neural_oracle=neural_oracle,
        env=env,
        output_dir=args.output_dir,
        feature_specs=feature_specs,
        num_episodes=args.num_episodes,
        verbose=(local_rank == 0),
    )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
