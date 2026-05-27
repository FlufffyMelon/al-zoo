#!/usr/bin/env python3
"""
Batch evaluation of uncertainty correlations across checkpoints.

This script reproduces the calculation of energy/force errors, plotting,
and correlation analysis that previously lived in `evaluate_uncertainty.ipynb`.
It loads trajectories from an ASE database, evaluates both the online model
and the neural oracle for each checkpoint pair, computes error metrics, saves
plots, and records correlation summaries.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import orjson
import torch
from ase.db import connect
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data
from torch_scatter import scatter
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from GOLF.utils.training_utils import load_checkpoint_with_remapping  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate uncertainty correlations across checkpoints."
    )
    parser.add_argument(
        "--trajectories-db",
        type=Path,
        required=True,
        help="Path to ASE database containing evaluation trajectories.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        required=True,
        help="Directory containing paired `light_cp_epoch_*_nnp` and `full_cp_epoch_*_neural_oracle` checkpoints.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Hydra/OmegaConf config used to instantiate the DimeNet++ models.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "uncertainty_sweep",
        help="Directory where metrics, plots, and correlation summary are stored.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Fallback device used when specific device flags are omitted.",
    )
    parser.add_argument(
        "--parallel-eval",
        action="store_true",
        help="Evaluate online and neural oracle models in parallel. When omitted, "
        "parallel mode is enabled automatically if the devices differ.",
    )
    parser.add_argument(
        "--mini-batch-size",
        type=int,
        default=20,
        help="Mini-batch size for trajectory evaluation.",
    )
    parser.add_argument(
        "--delta-energy-thresh",
        "--energy-variance-thresh",
        dest="energy_variance_thresh",
        type=float,
        default=1e-5,
        help=(
            "Threshold for colouring points by neural-oracle ΔE. "
            "Deprecated flag name preserved for backward compatibility."
        ),
    )
    parser.add_argument(
        "--force-variance-thresh",
        type=float,
        default=1e-5,
        help="Threshold for colouring points by neural-oracle ΔF.",
    )
    parser.add_argument(
        "--force-norm-low",
        type=float,
        default=0.0,
        help="Lower bound when filtering by true force norms.",
    )
    parser.add_argument(
        "--force-norm-high",
        type=float,
        default=1.0,
        help="Upper bound when filtering by true force norms.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        nargs="*",
        help="Optional list of epochs to evaluate. Defaults to all discovered checkpoints.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Show matplotlib figures while processing (default saves only).",
    )
    parser.add_argument(
        "--plots",
        nargs="+",
        choices=[
            "plot_force_energy_mae_vs_uncertainty",
        ],
        default=["plot_force_energy_mae_vs_uncertainty"],
        help=(
            "Select one or more plots to generate. Defaults to "
            "'plot_force_energy_mae_vs_uncertainty'."
        ),
    )
    return parser.parse_args()


def load_trajectories(trajectories_db: Path) -> Dict[Tuple[int, int], List[object]]:
    """Load trajectories from an ASE database and group them by (moses_id, conformation_id)."""
    trajectories_dict: Dict[Tuple[int, int], List[object]] = {}
    with connect(str(trajectories_db)) as db:
        for row in db.select():
            moses_id = getattr(row, "moses_id", None)
            conformation_id = getattr(row, "conformation_id", None)
            if moses_id is None or conformation_id is None:
                continue
            key = (moses_id, conformation_id)
            trajectories_dict.setdefault(key, []).append(row)

    for key, entries in trajectories_dict.items():
        entries.sort(key=lambda conf: getattr(conf, "iteration", 0))

    return trajectories_dict


def ase_row_to_data(row) -> Data:
    """Convert an ASE trajectory row into a PyTorch Geometric `Data` object."""
    pos = torch.tensor(row.positions, dtype=torch.float32)
    z = torch.tensor(row.numbers, dtype=torch.long)

    data = Data(pos=pos, z=z)

    row_data = row["data"]
    energy_list = row_data.get("energy")
    if energy_list is not None:
        energy = torch.tensor(energy_list, dtype=torch.float32).view(-1)
        data.y = energy
        data.energy = energy

    forces_list = row_data.get("forces")
    if forces_list is not None:
        data.forces = torch.tensor(forces_list, dtype=torch.float32)

    return data


def set_gt_labels(
    trajectories_dict: Dict[Tuple[int, int], List[object]],
) -> Dict[Tuple[int, int], Dict[str, List[np.ndarray]]]:
    ground_truth_labels: Dict[Tuple[int, int], Dict[str, List[np.ndarray]]] = {}
    for conf_id in tqdm(trajectories_dict, desc="Collect GT labels"):
        energies: List[float] = []
        forces: List[np.ndarray] = []
        for conf in trajectories_dict[conf_id]:
            energies.append(conf["data"]["energy"][0])
            forces.append(conf["data"]["forces"])
        ground_truth_labels[conf_id] = {"energies": energies, "forces": forces}
    return ground_truth_labels


def evaluate_trajectories(
    trajectories_dict: Dict[Tuple[int, int], List[object]],
    nnp: torch.nn.Module,
    mini_batch_size: int,
    device: torch.device,
    progress_desc: str | None = None,
    progress_position: int = 0,
    progress_disable: bool = False,
) -> Dict[Tuple[int, int], Dict[str, List[np.ndarray]]]:
    nnp.eval()
    nnp.to(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    model_predictions: Dict[Tuple[int, int], Dict[str, List[np.ndarray]]] = {}
    conf_ids = list(trajectories_dict.keys())
    iterator = tqdm(
        conf_ids,
        desc=progress_desc or "Evaluate trajectories",
        position=progress_position,
        leave=False,
        disable=progress_disable,
    )

    for conf_id in iterator:
        model_predictions[conf_id] = {
            "energies": [],
            "forces": [],
            "energy_variance": [],
            "force_variance": [],
        }
        confs = trajectories_dict[conf_id]
        for start in range(0, len(confs), mini_batch_size):
            batch_confs = confs[start : start + mini_batch_size]
            batch = Batch.from_data_list(
                [ase_row_to_data(conf) for conf in batch_confs]
            ).to(device)
            n_atoms = (batch.ptr[1:] - batch.ptr[:-1]).tolist()
            (
                predicted_energies,
                predicted_forces,
                predicted_energy_variance,
                predicted_force_variance,
            ) = nnp(batch)
            predicted_energies = predicted_energies.detach().cpu().numpy()
            predicted_forces = predicted_forces.detach().cpu()
            predicted_forces = torch.split(predicted_forces, n_atoms)
            model_predictions[conf_id]["energies"].extend(predicted_energies.tolist())
            model_predictions[conf_id]["forces"].extend(
                force.numpy() for force in predicted_forces
            )

            predicted_energy_variance = predicted_energy_variance.detach().cpu()
            predicted_force_variance = predicted_force_variance.detach().cpu()
            energy_variance = scatter(
                predicted_energy_variance, batch.batch.cpu(), dim=0, reduce="max"
            ).numpy()
            force_variance = scatter(
                predicted_force_variance, batch.batch.cpu(), dim=0, reduce="max"
            ).numpy()
            model_predictions[conf_id]["energy_variance"].extend(
                energy_variance.tolist()
            )
            model_predictions[conf_id]["force_variance"].extend(force_variance.tolist())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model_predictions


def calculate_metrics(
    trajectories_dict,
    ground_truth_labels,
    online_model_predictions,
):
    energy_mae = []
    force_mae = []
    force_norm = []
    energy_mape = []
    force_rel_error = []
    energy_variance = []
    force_variance = []
    for conf_id in trajectories_dict:
        for i in range(len(trajectories_dict[conf_id])):
            pred_energy = online_model_predictions[conf_id]["energies"][i]
            true_energy = ground_truth_labels[conf_id]["energies"][i]
            energy_diff = abs(pred_energy - true_energy)
            energy_mae.append(energy_diff)
            energy_mape.append(energy_diff / max(abs(true_energy), 1e-8))

            pred_force = np.array(online_model_predictions[conf_id]["forces"][i])
            true_force = np.array(ground_truth_labels[conf_id]["forces"][i])
            force_mae.append(np.mean(np.abs(pred_force - true_force)))

            true_force_norm = np.linalg.norm(true_force.reshape(-1))
            true_force_norm = max(true_force_norm, 1e-8)
            force_norm.append(true_force_norm)
            force_error_norm = np.linalg.norm((pred_force - true_force).reshape(-1))
            force_rel_error.append(force_error_norm / true_force_norm)

            pred_energy_variance = np.array(
                online_model_predictions[conf_id]["energy_variance"][i]
            )
            pred_force_variance = np.array(
                online_model_predictions[conf_id]["force_variance"][i]
            )
            energy_variance.append(pred_energy_variance)
            force_variance.append(pred_force_variance)

    return (
        energy_mae,
        force_mae,
        force_norm,
        energy_mape,
        force_rel_error,
        energy_variance,
        force_variance,
    )


def filter_metrics(
    energy_mae,
    force_mae,
    force_norm,
    energy_mape,
    force_rel_error,
    energy_variance,
    force_variance,
    low: float,
    high: float,
):
    force_norm = np.array(force_norm)
    mask = np.logical_and(force_norm >= low, force_norm <= high)

    return (
        np.array(energy_mae)[mask],
        np.array(force_mae)[mask],
        force_norm[mask],
        np.array(energy_mape)[mask],
        np.array(force_rel_error)[mask],
        np.array(energy_variance)[mask],
        np.array(force_variance)[mask],
    )


def plot_force_energy_mae_vs_uncertainty(
    energy_mae,
    force_mae,
    energy_variance,
    force_variance,
    energy_variance_thresh=1e-5,
    force_variance_thresh=1e-5,
    save_path=None,
    show=True,
):
    fig, axes = plt.subplots(1, 4, figsize=(12, 5))
    color_map = np.where(
        energy_variance > energy_variance_thresh, "tab:red", "tab:green"
    )
    # Forces MAE vs. neural oracle uncertainty w/threshold coloring
    for color in ["tab:red", "tab:green"]:
        idx = color_map == color
        axes[0].scatter(
            energy_variance[idx],
            force_mae[idx],
            c=color,
            label=f"Energy Variance > {energy_variance_thresh}"
            if color == "tab:red"
            else f"Energy Variance ≤ {energy_variance_thresh}",
        )
    axes[0].set_xlabel("Neural Oracle Uncertainty (ΔE)")
    axes[0].set_ylabel("Forces MAE")
    axes[0].set_title(
        "Forces MAE vs Neural Oracle Uncertainty\nColored by ΔE threshold"
    )
    axes[0].set_xlim(-1, 1)
    axes[0].legend()

    # Energy MAE vs. neural oracle uncertainty w/threshold coloring
    for color in ["tab:red", "tab:green"]:
        idx = color_map == color
        axes[1].scatter(
            energy_variance[idx],
            energy_mae[idx],
            c=color,
            label=f"Energy Variance > {energy_variance_thresh}"
            if color == "tab:red"
            else f"Energy Variance ≤ {energy_variance_thresh}",
        )
    axes[1].set_xlabel("Neural Oracle Uncertainty (ΔE)")
    axes[1].set_ylabel("Energy MAE")
    axes[1].set_title(
        "Energy MAE vs Neural Oracle Uncertainty\nColored by ΔE threshold"
    )
    axes[1].set_xlim(-1, 1)
    axes[1].legend()

    color_map = np.where(force_variance > force_variance_thresh, "tab:red", "tab:green")
    for color in ["tab:red", "tab:green"]:
        idx = color_map == color
        axes[2].scatter(
            force_variance[idx],
            force_mae[idx],
        )
    axes[2].set_xlabel("Neural Oracle Uncertainty (ΔF)")
    axes[2].set_ylabel("Forces MAE")
    axes[2].set_title(
        "Forces MAE vs Neural Oracle Uncertainty\nColored by ΔF threshold"
    )
    axes[2].set_xlim(-1, 1)
    axes[2].legend()

    for color in ["tab:red", "tab:green"]:
        idx = color_map == color
        axes[3].scatter(
            force_variance[idx],
            energy_mae[idx],
        )
    axes[3].set_xlabel("Neural Oracle Uncertainty (ΔF)")
    axes[3].set_ylabel("Energy MAE")
    axes[3].set_title(
        "Energy MAE vs Neural Oracle Uncertainty\nColored by ΔF threshold"
    )
    axes[3].set_xlim(-1, 1)
    axes[3].legend()

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axes


def calculate_correlation(errors, uncertainty):
    errors = np.asarray(errors)
    uncertainty = np.asarray(uncertainty)

    if not (len(errors) == len(uncertainty)):
        raise ValueError("Input arrays must have the same length.")

    return float(np.corrcoef(errors, uncertainty)[0, 1])


def write_correlation_summary(
    correlation_summary: List[Dict[str, float]], run_dir: Path
) -> None:
    correlations_path = run_dir / "correlation_summary.json"
    with open(correlations_path, "wb") as fh:
        fh.write(orjson.dumps(correlation_summary, option=orjson.OPT_INDENT_2))


def plot_correlation_summary(
    correlation_summary: List[Dict[str, float]],
    plots_dir: Path,
    show_plots: bool,
) -> None:
    if not correlation_summary:
        return

    epochs = [entry["epoch"] for entry in correlation_summary]
    energy_mae_energy_variance_corr = [
        entry["pearson_energy_mae_energy_variance"] for entry in correlation_summary
    ]
    force_mae_force_variance_corr = [
        entry["pearson_force_mae_force_variance"] for entry in correlation_summary
    ]
    energy_mae_force_variance_corr = [
        entry["pearson_energy_mae_force_variance"] for entry in correlation_summary
    ]
    force_mae_energy_variance_corr = [
        entry["pearson_force_mae_energy_variance"] for entry in correlation_summary
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        epochs, energy_mae_energy_variance_corr, marker="o", label="Energy MAE vs ΔE"
    )
    ax.plot(epochs, force_mae_force_variance_corr, marker="o", label="Force MAE vs ΔF")
    ax.plot(
        epochs, energy_mae_force_variance_corr, marker="o", label="Energy MAE vs ΔF"
    )
    ax.plot(epochs, force_mae_energy_variance_corr, marker="o", label="Force MAE vs ΔE")
    ax.set_xlabel("Checkpoint Epoch")
    ax.set_ylabel("Pearson Correlation")
    ax.set_title("Correlation between Neural Oracle ΔE and MAE metrics")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    corr_plot_path = plots_dir / "correlation_vs_epoch.png"
    fig.savefig(corr_plot_path, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def load_model_mve(model_config_path, online_model_checkpoint, device: torch.device):
    dimenet_cfg = OmegaConf.load(model_config_path)

    mve_model = instantiate(dimenet_cfg).to(device)
    mve_model.eval()
    load_checkpoint_with_remapping(
        mve_model,
        online_model_checkpoint,
        map_location=device,
    )
    print(f"Loaded DimeNet++ weights from {online_model_checkpoint}")
    print(f"Number of parameters: {mve_model.num_params}")

    return mve_model


def discover_checkpoints(
    checkpoint_root: Path, epochs: Iterable[int] | None
) -> List[Tuple[int, Path, Path]]:
    epoch_pattern = re.compile(r"epoch_(\d+)_")
    online_candidates: List[Tuple[int, Path]] = []
    for ckpt_path in glob.glob(str(checkpoint_root / "light_cp_epoch_*_nnp")):
        match = epoch_pattern.search(os.path.basename(ckpt_path))
        if match:
            epoch = int(match.group(1))
            if epochs is None or epoch in epochs:
                online_candidates.append((epoch, Path(ckpt_path)))

    online_candidates.sort(key=lambda item: item[0])
    return online_candidates


def main():
    args = parse_args()

    def _resolve_device(name: str) -> torch.device:
        if name.startswith("cuda") and not torch.cuda.is_available():
            raise SystemExit(
                f"Requested CUDA device '{name}' but CUDA is not available."
            )
        return torch.device(name)

    base_device = _resolve_device(args.device)

    checkpoints = discover_checkpoints(
        args.checkpoint_root, set(args.epochs) if args.epochs else None
    )
    if not checkpoints:
        raise SystemExit(
            "No checkpoint pairs discovered. Adjust --checkpoint-root or --epochs."
        )

    trajectories_dict = load_trajectories(args.trajectories_db)
    ground_truth_labels = set_gt_labels(trajectories_dict)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / run_tag
    plots_dir = run_dir / "plots"
    metrics_dir = run_dir / "metrics"
    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    correlation_summary: List[Dict[str, float]] = []

    for epoch, online_ckpt in checkpoints:
        print(f"Processing epoch {epoch} -> online: {online_ckpt.name} [{base_device}]")
        mve_model = load_model_mve(args.model_config, online_ckpt, base_device)

        mve_predictions = evaluate_trajectories(
            trajectories_dict,
            mve_model,
            mini_batch_size=args.mini_batch_size,
            device=base_device,
            progress_desc=f"Online eval (epoch {epoch})",
        )

        metrics = calculate_metrics(
            trajectories_dict,
            ground_truth_labels,
            mve_predictions,
        )
        filtered = filter_metrics(
            *metrics,
            low=args.force_norm_low,
            high=args.force_norm_high,
        )
        (
            energy_mae,
            force_mae,
            force_norm,
            energy_mape,
            force_rel_error,
            energy_variance,
            force_variance,
        ) = filtered

        # Rewrite to work with any set of metrics
        corr_dict = {}
        corr_dict["pearson_energy_mae_energy_variance"] = calculate_correlation(
            energy_mae, energy_variance
        )
        corr_dict["pearson_energy_mae_force_variance"] = calculate_correlation(
            energy_mae, force_variance
        )
        corr_dict["pearson_force_mae_energy_variance"] = calculate_correlation(
            force_mae, energy_variance
        )
        corr_dict["pearson_force_mae_force_variance"] = calculate_correlation(
            force_mae, force_variance
        )
        corr_dict["epoch"] = epoch
        correlation_summary.append(corr_dict)
        write_correlation_summary(correlation_summary, run_dir)

        metrics_path = metrics_dir / f"metrics_epoch_{epoch:04d}.npz"
        np.savez(
            metrics_path,
            energy_mae=energy_mae,
            force_mae=force_mae,
            force_norm=force_norm,
            energy_mape=energy_mape,
            force_rel_error=force_rel_error,
            energy_variance=energy_variance,
            force_variance=force_variance,
        )

        for plot_name in args.plots:
            plot_path = plots_dir / f"{plot_name}_epoch_{epoch:04d}.png"
            if plot_name == "plot_force_energy_mae_vs_uncertainty":
                plot_force_energy_mae_vs_uncertainty(
                    energy_mae,
                    force_mae,
                    energy_variance,
                    force_variance,
                    energy_variance_thresh=args.energy_variance_thresh,
                    force_variance_thresh=args.force_variance_thresh,
                    save_path=plot_path,
                    show=args.show_plots,
                )
            else:
                raise ValueError(f"Unsupported plot selection: {plot_name}")

        del mve_model, mve_predictions
        if torch.cuda.is_available():
            cleared = set()
            if (
                isinstance(base_device, torch.device)
                and base_device.type == "cuda"
                and base_device.index not in cleared
            ):
                with torch.cuda.device(base_device):
                    torch.cuda.empty_cache()
                cleared.add(base_device.index)

    if correlation_summary:
        plot_correlation_summary(correlation_summary, plots_dir, args.show_plots)
    else:
        print("No checkpoints processed; correlation summary is empty.")

    print(f"Outputs written to {run_dir.resolve()}")


if __name__ == "__main__":
    main()
