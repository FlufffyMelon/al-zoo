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
from concurrent.futures import ThreadPoolExecutor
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
        "--online-device",
        type=str,
        default=None,
        help="Device string for the online actor (overrides --device).",
    )
    parser.add_argument(
        "--neural-device",
        type=str,
        default=None,
        help="Device string for the neural oracle (overrides --device).",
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
        type=float,
        default=-1e-4,
        help="Threshold for colouring points by neural-oracle ΔE.",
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
            "plot_force_energy_mae_vs_neural_oracle_delta_energy",
            "plot_force_energy_mae_vs_neural_oracle_force_energy_mae",
            "plot_force_energy_mape_vs_neural_oracle_force_energy_mae",
            "plot_force_mae_vs_different_uncertainties",
        ],
        default=["plot_force_energy_mae_vs_neural_oracle_force_energy_mae"],
        help=(
            "Select one or more plots to generate. Defaults to "
            "'plot_force_energy_mae_vs_neural_oracle_force_energy_mae'."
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
    *,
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
        model_predictions[conf_id] = {"energies": [], "forces": []}
        confs = trajectories_dict[conf_id]
        for start in range(0, len(confs), mini_batch_size):
            batch_confs = confs[start : start + mini_batch_size]
            batch = Batch.from_data_list(
                [ase_row_to_data(conf) for conf in batch_confs]
            ).to(device)
            n_atoms = (batch.ptr[1:] - batch.ptr[:-1]).tolist()
            predicted_energies, predicted_forces = nnp(batch)
            predicted_energies = predicted_energies.detach().cpu().numpy()
            predicted_forces = predicted_forces.detach().cpu()
            predicted_forces = torch.split(predicted_forces, n_atoms)
            model_predictions[conf_id]["energies"].extend(predicted_energies.tolist())
            model_predictions[conf_id]["forces"].extend(
                force.numpy() for force in predicted_forces
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return model_predictions


def calculate_metrics(
    trajectories_dict,
    ground_truth_labels,
    online_model_predictions,
    neural_oracle_predictions,
):
    trajectory_step = []
    energy_mae = []
    force_mae = []
    force_norm = []
    force_online_norm = []
    force_neural_oracle_norm = []
    energy_mape = []
    force_rel_error = []
    force_norm_diff_online_true = []
    force_norm_diff_online_neural_oracle = []
    energy_mae_online_neural_oracle = []
    force_mae_online_neural_oracle = []
    force_mse_online_neural_oracle = []
    force_cos_online_neural_oracle = []
    force_cos_online_true = []
    force_max_error_norm_online_neural_oracle = []
    neural_oracle_energy_prediction = []
    online_energy_prediction = []
    for conf_id in trajectories_dict:
        for i in range(0, len(trajectories_dict[conf_id])):
            trajectory_step.append(trajectories_dict[conf_id][i]["iteration"])
            pred_energy = online_model_predictions[conf_id]["energies"][i]
            neural_oracle_pred_energy = neural_oracle_predictions[conf_id]["energies"][
                i
            ]
            true_energy = ground_truth_labels[conf_id]["energies"][i]
            energy_diff = abs(pred_energy - true_energy)
            neural_oracle_energy_diff = abs(neural_oracle_pred_energy - pred_energy)
            energy_mae_online_neural_oracle.append(neural_oracle_energy_diff)
            energy_mae.append(energy_diff)
            energy_mape.append(energy_diff / max(abs(true_energy), 1e-8))

            pred_force = np.array(online_model_predictions[conf_id]["forces"][i])
            neural_oracle_pred_force = np.array(
                neural_oracle_predictions[conf_id]["forces"][i]
            )
            true_force = np.array(ground_truth_labels[conf_id]["forces"][i])
            force_mae_online_neural_oracle.append(
                np.mean(np.abs(neural_oracle_pred_force - pred_force))
            )
            force_mse_online_neural_oracle.append(
                ((neural_oracle_pred_force - pred_force) ** 2).mean()
            )
            cos_similarity_pred_neural_oracle = (
                neural_oracle_pred_force * pred_force
            ).sum(axis=1) / (
                np.linalg.norm(neural_oracle_pred_force, axis=1)
                * np.linalg.norm(pred_force, axis=1)
            )
            force_cos_online_neural_oracle.append(
                cos_similarity_pred_neural_oracle.mean()
            )
            cos_similarity_pred_true = (true_force * pred_force).sum(axis=1) / (
                np.linalg.norm(true_force, axis=1) * np.linalg.norm(pred_force, axis=1)
            )
            force_cos_online_true.append(cos_similarity_pred_true.mean())

            force_mae.append(np.mean(np.abs(pred_force - true_force)))

            true_force_norm = np.linalg.norm(true_force, axis=1).mean()
            force_norm.append(max(true_force_norm, 1e-8))
            force_norm_diff_online_true.append(
                np.abs(
                    np.linalg.norm(true_force, axis=1)
                    - np.linalg.norm(pred_force, axis=1)
                ).mean()
            )
            force_norm_diff_online_neural_oracle.append(
                np.abs(
                    np.linalg.norm(neural_oracle_pred_force, axis=1)
                    - np.linalg.norm(pred_force, axis=1)
                ).mean()
            )
            force_neural_oracle_norm.append(
                max(np.linalg.norm(neural_oracle_pred_force, axis=1).mean(), 1e-8)
            )
            force_online_norm.append(
                max(np.linalg.norm(pred_force, axis=1).mean(), 1e-8)
            )
            force_error_norm = np.linalg.norm((pred_force - true_force).reshape(-1))
            max_force_error_norm = np.max(force_error_norm)
            force_max_error_norm_online_neural_oracle.append(max_force_error_norm)
            force_rel_error.append(force_error_norm / true_force_norm)

            neural_oracle_energy_prediction.append(
                neural_oracle_predictions[conf_id]["energies"][i]
            )
            online_energy_prediction.append(
                online_model_predictions[conf_id]["energies"][i]
            )

    return (
        trajectory_step,
        energy_mae,
        force_mae,
        force_norm,
        force_neural_oracle_norm,
        force_online_norm,
        energy_mape,
        force_rel_error,
        force_norm_diff_online_true,
        force_norm_diff_online_neural_oracle,
        neural_oracle_energy_prediction,
        online_energy_prediction,
        energy_mae_online_neural_oracle,
        force_mae_online_neural_oracle,
        force_mse_online_neural_oracle,
        force_cos_online_neural_oracle,
        force_cos_online_true,
        force_max_error_norm_online_neural_oracle,
    )


def filter_metrics(
    trajectory_step,
    energy_mae,
    force_mae,
    force_norm,
    force_neural_oracle_norm,
    force_online_norm,
    energy_mape,
    force_rel_error,
    force_norm_diff_online_true,
    force_norm_diff_online_neural_oracle,
    neural_oracle_energy_prediction,
    online_energy_prediction,
    energy_mae_online_nural_oracle,
    force_mae_online_nural_oracle,
    force_mse_online_neural_oracle,
    force_cos_online_neural_oracle,
    force_cos_online_true,
    force_max_error_norm_online_neural_oracle,
    low: float,
    high: float,
):
    force_norm = np.array(force_norm)
    mask = np.logical_and(force_norm >= low, force_norm <= high)

    return (
        np.array(trajectory_step)[mask],
        np.array(energy_mae)[mask],
        np.array(force_mae)[mask],
        force_norm[mask],
        np.array(force_neural_oracle_norm)[mask],
        np.array(force_online_norm)[mask],
        np.array(energy_mape)[mask],
        np.array(force_rel_error)[mask],
        np.array(force_norm_diff_online_true)[mask],
        np.array(force_norm_diff_online_neural_oracle)[mask],
        np.array(neural_oracle_energy_prediction)[mask],
        np.array(online_energy_prediction)[mask],
        np.array(energy_mae_online_nural_oracle)[mask],
        np.array(force_mae_online_nural_oracle)[mask],
        np.array(force_mse_online_neural_oracle)[mask],
        np.array(force_cos_online_neural_oracle)[mask],
        np.array(force_cos_online_true)[mask],
        np.array(force_max_error_norm_online_neural_oracle)[mask],
    )


def plot_force_mae_vs_different_uncertainties(
    force_mae,
    force_mse_online_neural_oracle,
    force_cos_online_neural_oracle,
    force_cos_online_true,
    force_max_error_norm_online_neural_oracle,
    force_norm,
    force_norm_diff_online_true,
    force_norm_diff_online_neural_oracle,
    force_online_norm,
    force_neural_oracle_norm,
    save_path=None,
    show=True,
):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].scatter(
        force_mse_online_neural_oracle / force_neural_oracle_norm,
        force_mae / force_norm,
    )
    axes[0].set_xlabel("MSE(F_online - F_neural_oracle) / ||F_neural_oracle||")
    axes[0].set_ylabel("Force MAE / ||F_true||")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title(
        "MSE(F_online - F_neural_oracle) / ||F_neural_oracle||\n"
        "vs Force MAE / ||F_true||"
    )

    axes[1].scatter(force_cos_online_neural_oracle, force_cos_online_true)
    axes[1].set_xlabel("cos(F_online, F_neural_oracle)")
    axes[1].set_ylabel("cos(F_online, F_true)")
    axes[1].set_title("cos(F_online, F_neural_oracle) vs cos(F_online, F_true)")

    axes[2].scatter(
        force_max_error_norm_online_neural_oracle / force_neural_oracle_norm,
        force_mae / force_norm,
    )
    axes[2].set_xlabel("Max Norm(F_online - F_neural_oracle) / ||F_neural_oracle||")
    axes[2].set_ylabel("Force MAE / ||F_true||")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_title(
        "Max Error Norm(F_online - F_neural_oracle) / ||F_neural_oracle||\n"
        "vs Force MAE / ||F_true||"
    )

    axes[3].scatter(force_norm_diff_online_neural_oracle, force_norm_diff_online_true)
    axes[3].set_xlabel("mean(||F_online|| - ||F_neural_oracle||")
    axes[3].set_ylabel("mean(||F_online|| - ||F_true||)")
    axes[3].set_title(
        "mean(||F_online|| - ||F_neural_oracle||) vs mean(||F_online|| - ||F_true||)"
    )

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axes


def plot_force_energy_mae_vs_neural_oracle_delta_energy(
    energy_mae,
    force_mae,
    neural_oracle_energy_prediction,
    delta_energy_thresh=-1e-4,
    save_path=None,
    show=True,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    neural_oracle_delta_energy = (
        neural_oracle_energy_prediction[:-1] - neural_oracle_energy_prediction[1:]
    )
    force_mae, energy_mae = force_mae[:-1], energy_mae[:-1]
    color_map = np.where(
        neural_oracle_delta_energy > delta_energy_thresh, "tab:red", "tab:green"
    )
    # Forces MAE vs. neural oracle uncertainty w/threshold coloring
    for color in ["tab:red", "tab:green"]:
        idx = color_map == color
        axes[0].scatter(
            neural_oracle_delta_energy[idx],
            force_mae[idx],
            c=color,
            label=f"ΔE > {delta_energy_thresh}"
            if color == "tab:red"
            else f"ΔE ≤ {delta_energy_thresh}",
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
            neural_oracle_delta_energy[idx],
            energy_mae[idx],
            c=color,
            label=f"ΔE > {delta_energy_thresh}"
            if color == "tab:red"
            else f"ΔE ≤ {delta_energy_thresh}",
        )
    axes[1].set_xlabel("Neural Oracle Uncertainty (ΔE)")
    axes[1].set_ylabel("Energy MAE")
    axes[1].set_title(
        "Energy MAE vs Neural Oracle Uncertainty\nColored by ΔE threshold"
    )
    axes[1].set_xlim(-1, 1)
    axes[1].legend()

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axes


def plot_force_energy_mae_vs_neural_oracle_force_energy_mae(
    energy_mae,
    force_mae,
    energy_mae_online_nural_oracle,
    force_mae_online_nural_oracle,
    save_path=None,
    show=True,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(energy_mae_online_nural_oracle, energy_mae)
    axes[0].set_xlabel("Energy MAE Online - Neural Oracle")
    axes[0].set_ylabel("Energy MAE")
    axes[0].set_title(
        "Energy MAE vs Neural Oracle Uncertainty\nColored by ΔE threshold"
    )
    axes[0].legend()

    axes[1].scatter(force_mae_online_nural_oracle, force_mae)
    axes[1].set_xlabel("Force MAE Online - Neural Oracle")
    axes[1].set_ylabel("Force MAE")
    axes[1].set_title("Force MAE vs Neural Oracle Uncertainty\nColored by ΔE threshold")
    axes[1].legend()

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axes


def plot_force_energy_mape_vs_neural_oracle_force_energy_mae(
    energy_mape,
    force_rel_error,
    energy_mae_online_nural_oracle,
    force_mae_online_nural_oracle,
    save_path=None,
    show=True,
):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].scatter(energy_mae_online_nural_oracle, energy_mape)
    axes[0].set_xlabel("Energy MAE Online - Neural Oracle")
    axes[0].set_ylabel("Energy MAPE")
    axes[0].set_title(
        "Energy MAPE vs Neural Oracle Uncertainty\nColored by ΔE threshold"
    )
    axes[0].legend()

    axes[1].scatter(force_mae_online_nural_oracle, energy_mape)
    axes[1].set_xlabel("Force MAE Online - Neural Oracle")
    axes[1].set_ylabel("Energy MAPE")
    axes[1].set_title("Force MAE vs Neural Oracle Uncertainty\nColored by ΔE threshold")
    axes[1].legend()

    axes[2].scatter(force_mae_online_nural_oracle, force_rel_error)
    axes[2].set_xlabel("Force MAE Online - Neural Oracle")
    axes[2].set_ylabel("Force REL Error")
    axes[2].set_title(
        "Force REL Error vs Neural Oracle Uncertainty\nColored by ΔE threshold"
    )
    axes[2].legend()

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

    num_corr_metrics = len(correlation_summary[0].keys()) - 1
    fig, ax = plt.subplots(figsize=(5 * num_corr_metrics, 5))

    epochs = [entry["epoch"] for entry in correlation_summary]
    for key in [key for key in correlation_summary[0].keys() if key != "epoch"]:
        corr = [entry[key] for entry in correlation_summary]
        ax.plot(epochs, corr, marker="o", label=key)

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


def load_models(
    model_config_path: Path,
    online_model_checkpoint: Path,
    neural_oracle_checkpoint: Path,
    online_device: torch.device,
    neural_device: torch.device,
):
    dimenet_cfg = OmegaConf.load(str(model_config_path))

    online_model = instantiate(dimenet_cfg).to(online_device)
    online_model.eval()
    load_checkpoint_with_remapping(
        online_model, str(online_model_checkpoint), map_location=online_device
    )

    neural_oracle_model = instantiate(dimenet_cfg).to(neural_device)
    neural_oracle_model.eval()
    load_checkpoint_with_remapping(
        neural_oracle_model, str(neural_oracle_checkpoint), map_location=neural_device
    )

    return online_model, neural_oracle_model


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

    paired: List[Tuple[int, Path, Path]] = []
    for epoch, online_ckpt in online_candidates:
        neural_ckpt = checkpoint_root / f"full_cp_epoch_{epoch}_neural_oracle"
        if neural_ckpt.exists():
            paired.append((epoch, online_ckpt, neural_ckpt))
        else:
            print(
                f"[WARN] Missing neural oracle checkpoint for epoch {epoch}: {neural_ckpt}"
            )
    return paired


def main():
    args = parse_args()

    def _resolve_device(name: str) -> torch.device:
        if name.startswith("cuda") and not torch.cuda.is_available():
            raise SystemExit(
                f"Requested CUDA device '{name}' but CUDA is not available."
            )
        return torch.device(name)

    base_device = _resolve_device(args.device)
    online_device = (
        _resolve_device(args.online_device) if args.online_device else base_device
    )
    neural_device = (
        _resolve_device(args.neural_device) if args.neural_device else base_device
    )

    checkpoint_pairs = discover_checkpoints(
        args.checkpoint_root, set(args.epochs) if args.epochs else None
    )
    if not checkpoint_pairs:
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

    for epoch, online_ckpt, neural_ckpt in checkpoint_pairs:
        use_parallel = args.parallel_eval or (online_device != neural_device)

        print(
            f"Processing epoch {epoch} -> online: {online_ckpt.name} [{online_device}], "
            f"neural-oracle: {neural_ckpt.name} [{neural_device}]"
        )
        online_model, neural_oracle_model = load_models(
            args.model_config, online_ckpt, neural_ckpt, online_device, neural_device
        )

        if use_parallel:
            with ThreadPoolExecutor(max_workers=2) as executor:
                online_future = executor.submit(
                    evaluate_trajectories,
                    trajectories_dict,
                    online_model,
                    mini_batch_size=args.mini_batch_size,
                    device=online_device,
                    progress_disable=True,
                )
                neural_future = executor.submit(
                    evaluate_trajectories,
                    trajectories_dict,
                    neural_oracle_model,
                    mini_batch_size=args.mini_batch_size,
                    device=neural_device,
                    progress_disable=True,
                )
                online_predictions = online_future.result()
                neural_predictions = neural_future.result()
        else:
            online_predictions = evaluate_trajectories(
                trajectories_dict,
                online_model,
                mini_batch_size=args.mini_batch_size,
                device=online_device,
                progress_desc=f"Online eval (epoch {epoch})",
            )
            neural_predictions = evaluate_trajectories(
                trajectories_dict,
                neural_oracle_model,
                mini_batch_size=args.mini_batch_size,
                device=neural_device,
                progress_desc=f"Neural eval (epoch {epoch})",
            )

        metrics = calculate_metrics(
            trajectories_dict,
            ground_truth_labels,
            online_predictions,
            neural_predictions,
        )
        filtered = filter_metrics(
            *metrics,
            low=args.force_norm_low,
            high=args.force_norm_high,
        )
        (
            trajectory_step,
            energy_mae,
            force_mae,
            force_norm,
            force_neural_oracle_norm,
            force_online_norm,
            energy_mape,
            force_rel_error,
            force_norm_diff_online_true,
            force_norm_diff_online_neural_oracle,
            neural_oracle_energy_prediction,
            online_energy_prediction,
            energy_mae_online_neural_oracle,
            force_mae_online_neural_oracle,
            force_mse_online_neural_oracle,
            force_cos_online_neural_oracle,
            force_cos_online_true,
            force_max_error_norm_online_neural_oracle,
        ) = filtered

        # Rewrite to work with any set of metrics
        corr_dict = {"epoch": epoch}
        corr_dict["force_norm_diff"] = calculate_correlation(
            force_norm_diff_online_true,
            force_norm_diff_online_neural_oracle,
        )
        corr_dict["force_mae_norm_vs_mse_norm"] = calculate_correlation(
            force_mae / force_norm,
            force_mse_online_neural_oracle / force_neural_oracle_norm,
        )
        corr_dict["force_cos"] = calculate_correlation(
            force_cos_online_true, force_cos_online_neural_oracle
        )
        corr_dict["force_mae_norm_vs_max_error_norm"] = calculate_correlation(
            force_mae / force_norm,
            force_max_error_norm_online_neural_oracle / force_neural_oracle_norm,
        )
        correlation_summary.append(corr_dict)
        write_correlation_summary(correlation_summary, run_dir)

        metrics_path = metrics_dir / f"metrics_epoch_{epoch:04d}.npz"
        np.savez(
            metrics_path,
            trajectory_step=trajectory_step,
            energy_mae=energy_mae,
            force_mae=force_mae,
            force_norm=force_norm,
            force_neural_oracle_norm=force_neural_oracle_norm,
            force_online_norm=force_online_norm,
            energy_mape=energy_mape,
            force_rel_error=force_rel_error,
            force_norm_diff_online_true=force_norm_diff_online_true,
            force_norm_diff_online_neural_oracle=force_norm_diff_online_neural_oracle,
            neural_oracle_energy_prediction=neural_oracle_energy_prediction,
            online_energy_prediction=online_energy_prediction,
            energy_mae_online_neural_oracle=energy_mae_online_neural_oracle,
            force_mae_online_neural_oracle=force_mae_online_neural_oracle,
            force_mse_online_neural_oracle=force_mse_online_neural_oracle,
            force_cos_online_neural_oracle=force_cos_online_neural_oracle,
            force_cos_online_true=force_cos_online_true,
            force_max_error_norm_online_neural_oracle=force_max_error_norm_online_neural_oracle,
        )

        for plot_name in args.plots:
            plot_path = plots_dir / f"{plot_name}_epoch_{epoch:04d}.png"
            if plot_name == "plot_force_energy_mae_vs_neural_oracle_delta_energy":
                plot_force_energy_mae_vs_neural_oracle_delta_energy(
                    energy_mae,
                    force_mae,
                    neural_oracle_energy_prediction,
                    delta_energy_thresh=args.delta_energy_thresh,
                    save_path=plot_path,
                    show=args.show_plots,
                )
            elif plot_name == "plot_force_energy_mae_vs_neural_oracle_force_energy_mae":
                plot_force_energy_mae_vs_neural_oracle_force_energy_mae(
                    energy_mae,
                    force_mae,
                    energy_mae_online_neural_oracle,
                    force_mae_online_neural_oracle,
                    save_path=plot_path,
                    show=args.show_plots,
                )
            elif (
                plot_name == "plot_force_energy_mape_vs_neural_oracle_force_energy_mae"
            ):
                plot_force_energy_mape_vs_neural_oracle_force_energy_mae(
                    energy_mape,
                    force_rel_error,
                    energy_mae_online_neural_oracle,
                    force_mae_online_neural_oracle,
                    save_path=plot_path,
                    show=args.show_plots,
                )
            elif plot_name == "plot_force_mae_vs_different_uncertainties":
                plot_force_mae_vs_different_uncertainties(
                    force_mae,
                    force_mse_online_neural_oracle,
                    force_cos_online_neural_oracle,
                    force_cos_online_true,
                    force_max_error_norm_online_neural_oracle,
                    force_norm,
                    force_norm_diff_online_true,
                    force_norm_diff_online_neural_oracle,
                    force_online_norm,
                    force_neural_oracle_norm,
                    save_path=plot_path,
                    show=args.show_plots,
                )
            else:
                raise ValueError(f"Unsupported plot selection: {plot_name}")

        del online_model, neural_oracle_model, online_predictions, neural_predictions
        if torch.cuda.is_available():
            cleared = set()
            for dev in (online_device, neural_device):
                if (
                    isinstance(dev, torch.device)
                    and dev.type == "cuda"
                    and dev.index not in cleared
                ):
                    with torch.cuda.device(dev):
                        torch.cuda.empty_cache()
                    cleared.add(dev.index)

    if correlation_summary:
        plot_correlation_summary(correlation_summary, plots_dir, args.show_plots)
    else:
        print("No checkpoints processed; correlation summary is empty.")

    print(f"Outputs written to {run_dir.resolve()}")


if __name__ == "__main__":
    main()
