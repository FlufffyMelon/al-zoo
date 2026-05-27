#!/usr/bin/env python3
"""
Ground-truth force MAE evaluation for a single model checkpoint.

Evaluates one NNP model on trajectories from an ASE database and computes the
per-molecule mean absolute error (MAE) between predicted and ground-truth (DFT)
forces.

Metrics:
    gt_force_mae              - mean per-atom MAE(F_predicted, F_true)
    gt_energy_mae             - |E_predicted - E_true|
    mean_predicted_force_norm - mean per-atom ||F_predicted||

Outputs:
    <output-dir>/<timestamp>/metrics.npz   - per-step metric arrays
    <output-dir>/<timestamp>/summary.json  - global mean/std/min/max

Example usage:
    python compute_force_mae.py \
        --trajectories-db /path/to/trajectories.db \
        --checkpoint /path/to/light_cp_iter_500_nnp \
        --model-config /path/to/configs/model/dimenetplusplus_oc.yaml \
        --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from ase.db import connect
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Make sure GOLF package is importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from GOLF.uncertainty.uncertainty_metrics import compute_force_abs_error


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute ground-truth force MAE for a single model."
    )
    p.add_argument(
        "--trajectories-db",
        type=Path,
        required=True,
        help="Path to ASE database with evaluation trajectories.",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the NNP checkpoint.",
    )
    p.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Hydra/OmegaConf YAML config for instantiating DimeNet++.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "force_mae",
        help="Root directory for outputs.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Torch device string.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Mini-batch size for trajectory evaluation.",
    )
    p.add_argument(
        "--has-prefix",
        action="store_true",
        default=True,
        help="Checkpoint has 'module.nnp.' key prefix (default True).",
    )
    p.add_argument(
        "--no-prefix",
        action="store_true",
        help="Checkpoint has clean keys (no prefix).",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_trajectories(
    db_path: Path,
) -> Dict[Tuple[int, int], List[object]]:
    """Load ASE DB rows grouped by (moses_id, conformation_id), sorted by iteration."""
    trajectories: Dict[Tuple[int, int], List[object]] = {}
    with connect(str(db_path)) as db:
        for row in db.select():
            moses_id = getattr(row, "moses_id", None)
            conformation_id = getattr(row, "conformation_id", None)
            if moses_id is None or conformation_id is None:
                continue
            trajectories.setdefault((moses_id, conformation_id), []).append(row)

    for entries in trajectories.values():
        entries.sort(key=lambda r: getattr(r, "iteration", 0))

    return trajectories


def ase_row_to_data(row) -> Data:
    """Convert an ASE DB row to a PyG Data object (pos, z)."""
    return Data(
        pos=torch.tensor(row.positions, dtype=torch.float32),
        z=torch.tensor(row.numbers, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
def strip_prefix(state_dict: dict, prefix: str = "module.nnp.") -> dict:
    """Remove a key prefix from every entry in a state dict."""
    out = {}
    for k, v in state_dict.items():
        new_key = k[len(prefix) :] if k.startswith(prefix) else k
        out[new_key] = v
    return out


def load_model(
    cfg,
    checkpoint_path: Path,
    device: torch.device,
    has_prefix: bool = True,
) -> torch.nn.Module:
    """Instantiate a DimeNet++ from cfg, load weights, move to device."""
    model = instantiate(cfg).to(device)
    model.eval()

    weights = torch.load(str(checkpoint_path), map_location=device)
    if has_prefix:
        weights = strip_prefix(weights)
    model.load_state_dict(weights)
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_trajectories(
    trajectories: Dict[Tuple[int, int], List[object]],
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    desc: str = "Eval",
) -> Dict[Tuple[int, int], List[np.ndarray]]:
    """Run model on every conformation.

    Returns {conf_id: [forces_step0, forces_step1, ...]} where each
    entry is a numpy array of shape (n_atoms, 3).
    """
    predictions: Dict[Tuple[int, int], List[np.ndarray]] = {}
    for conf_id in tqdm(trajectories, desc=desc, leave=False):
        confs = trajectories[conf_id]
        mol_forces: List[np.ndarray] = []
        mol_energy: List[np.ndarray] = []
        for start in range(0, len(confs), batch_size):
            batch_confs = confs[start : start + batch_size]
            batch = Batch.from_data_list([ase_row_to_data(c) for c in batch_confs]).to(
                device
            )
            n_atoms = (batch.ptr[1:] - batch.ptr[:-1]).tolist()

            energy, forces = model(batch)
            forces = forces.detach().cpu()
            energy = energy.detach().cpu()
            mol_forces.extend(f.numpy() for f in torch.split(forces, n_atoms))
            mol_energy.extend(
                e.numpy() for e in energy
            )  # energy is already per-molecule

        assert len(mol_forces) == len(confs) and len(mol_energy) == len(confs), (
            f"Mismatch: got {len(mol_forces)} forces and {len(mol_energy)} energies "
            f"for {len(confs)} conformations in trajectory {conf_id}"
        )

        predictions[conf_id] = (mol_forces, mol_energy)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return predictions


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------
def compute_gt_force_energy_mae(
    trajectories: Dict[Tuple[int, int], List[object]],
    predictions: Dict[Tuple[int, int], List[np.ndarray]],
) -> Dict[str, np.ndarray]:
    """Compute per-step ground-truth force MAE and predicted force norms.

    Returns a dict with keys:
        gt_force_mae             - MAE(F_predicted, F_true) per step
        gt_energy_mae            - |E_predicted - E_true| per step
        mean_predicted_force_norm - mean per-atom ||F_predicted|| per step
    """
    gt_force_mae_list: List[float] = []
    gt_energy_mae_list: List[float] = []
    mean_pred_force_norm_list: List[float] = []

    for conf_id in trajectories:
        confs = trajectories[conf_id]
        forces, energies = predictions[conf_id]
        for i in range(len(confs)):
            pred_f = torch.tensor(forces[i], dtype=torch.float32)
            # ASE row uses .data dict for extra properties
            true_forces_np = confs[i].data.get("forces")
            true_energy_np = confs[i].data.get("energy")
            assert true_forces_np is not None and true_energy_np is not None, (
                f"Missing ground-truth forces or energy at {conf_id} step {i}"
            )
            true_f = torch.tensor(true_forces_np, dtype=torch.float32)
            assert pred_f.shape == true_f.shape, (
                f"Shape mismatch at {conf_id} step {i}: "
                f"predicted {pred_f.shape} vs true {true_f.shape}"
            )
            batch_idx = torch.zeros(pred_f.shape[0], dtype=torch.long)
            force_mae = compute_force_abs_error(
                pred_f, true_f, batch_idx, aggregation="mean"
            )

            energy_mae = np.abs(energies[i] - true_energy_np).item()
            mean_pred_norm = float(pred_f.norm(dim=-1).mean().item())

            gt_force_mae_list.append(force_mae.item())
            gt_energy_mae_list.append(energy_mae)
            mean_pred_force_norm_list.append(mean_pred_norm)

    return {
        "gt_force_mae": np.array(gt_force_mae_list),
        "gt_energy_mae": np.array(gt_energy_mae_list),
        "mean_predicted_force_norm": np.array(mean_pred_force_norm_list),
    }


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def save_results(metrics: Dict[str, np.ndarray], run_dir: Path) -> None:
    """Save per-step metrics (.npz) and a human-readable summary (.json)."""
    run_dir.mkdir(parents=True, exist_ok=True)

    np.savez(run_dir / "metrics.npz", **metrics)

    summary = {}
    for name, arr in metrics.items():
        summary[name] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "count": int(len(arr)),
        }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {run_dir.resolve()}")


def print_summary(metrics: Dict[str, np.ndarray]) -> None:
    header = f"{'Metric':<40} {'mean':>12} {'std':>12} {'min':>12} {'max':>12}"
    print(f"\n{header}")
    print("-" * len(header))
    for name, arr in metrics.items():
        print(
            f"{name:<40} {arr.mean():>12.6f} {arr.std():>12.6f} "
            f"{arr.min():>12.6f} {arr.max():>12.6f}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    # Resolve device
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"CUDA device '{args.device}' requested but unavailable.")

    has_prefix = args.has_prefix and not args.no_prefix

    print(f"Device          : {device}")
    print(f"Trajectories DB : {args.trajectories_db}")
    print(f"Checkpoint      : {args.checkpoint}  (prefix={has_prefix})")
    print(f"Model config    : {args.model_config}")

    # Load data
    trajectories = load_trajectories(args.trajectories_db)
    n_steps = sum(len(v) for v in trajectories.values())
    print(f"Loaded {len(trajectories)} trajectories ({n_steps} total steps)")

    # Load model
    model_cfg = OmegaConf.load(str(args.model_config))
    model = load_model(model_cfg, args.checkpoint, device, has_prefix=has_prefix)

    # Evaluate
    predictions = evaluate_trajectories(
        trajectories, model, device, args.batch_size, desc="Eval"
    )

    # Free model memory
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Compute metrics
    metrics = compute_gt_force_energy_mae(trajectories, predictions)
    print_summary(metrics)

    # Save
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / run_tag
    save_results(metrics, run_dir)


if __name__ == "__main__":
    main()
