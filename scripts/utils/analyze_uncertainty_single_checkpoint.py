#!/usr/bin/env python3
"""
Batch evaluation of uncertainty metrics for a single checkpoint pair.

Loads trajectories from either an ASE database (--data-format ase) or an LMDB
database (--data-format lmdb), evaluates both the online model and the neural
oracle, computes per-state disagreement features and ground-truth metrics, and
saves results to .npz and summary .json.

Uncertainty features are fully config-driven via --features-config (required).

Outputs:
    <output-dir>/<timestamp>/metrics/metrics.npz  - per-step metric arrays
    <output-dir>/<timestamp>/summary.json         - global mean/std/min/max
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from GOLF.utils.training_utils import load_checkpoint_with_remapping  # noqa: E402

EPS = 1e-10


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate uncertainty metrics for a single checkpoint pair."
    )
    p.add_argument("--trajectories-db", type=Path, required=True)
    p.add_argument("--baseline-checkpoint", type=Path, required=True)
    p.add_argument("--neural-oracle-checkpoint", type=Path, required=True)
    p.add_argument(
        "--model-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "model" / "dimenetplusplus_oc.yaml",
    )
    p.add_argument(
        "--features-config",
        type=Path,
        required=True,
        help="YAML config with uncertainty_features list (required).",
    )
    p.add_argument(
        "--data-format",
        choices=["ase", "lmdb"],
        required=True,
        help="Database format: 'ase' for ASE DB, 'lmdb' for LMDB with orjson/zlib records.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "uncertainty_single_checkpoint",
    )
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--online-device", type=str, default=None)
    p.add_argument("--neural-device", type=str, default=None)
    p.add_argument("--parallel-eval", action="store_true")
    p.add_argument("--mini-batch-size", type=int, default=20)
    # Model loading flags
    p.add_argument("--online-has-prefix", action="store_true", default=True)
    p.add_argument("--no-online-prefix", action="store_true")
    p.add_argument("--oracle-has-prefix", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_feature_specs(features_config: Path) -> List[Dict[str, Any]]:
    cfg = OmegaConf.load(str(features_config))
    specs = cfg.get("uncertainty_features")
    if specs is None:
        raise ValueError(f"`uncertainty_features` key not found in {features_config}")
    return OmegaConf.to_container(specs, resolve=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_trajectories_ase(db_path: Path) -> Dict[Tuple[int, int], List[object]]:
    from ase.db import connect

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


def _load_trajectories_lmdb(db_path: Path) -> Dict[Any, List[object]]:
    import lmdb
    import orjson
    import zlib

    trajectories: Dict[Any, List[object]] = {}
    env = lmdb.open(
        str(db_path),
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=1,
    )
    with env.begin() as txn:
        for _, val in txn.cursor():
            row = orjson.loads(zlib.decompress(val))
            sid = row.get("system_id")
            if sid is None:
                continue
            trajectories.setdefault(sid, []).append(row)
    for entries in trajectories.values():
        entries.sort(key=lambda r: r.get("iteration", 0))
    return trajectories


def load_trajectories(db_path: Path, data_format: str) -> Dict:
    if data_format == "ase":
        return _load_trajectories_ase(db_path)
    return _load_trajectories_lmdb(db_path)


def _ase_row_to_data(row) -> Data:
    data = Data(
        pos=torch.tensor(row.positions, dtype=torch.float32),
        z=torch.tensor(row.numbers, dtype=torch.long),
    )
    row_data = row["data"]
    energy = row_data.get("energy")
    if energy is not None:
        data.energy = torch.tensor(energy, dtype=torch.float32).view(-1)
    forces = row_data.get("forces")
    if forces is not None:
        data.forces = torch.tensor(forces, dtype=torch.float32)
    return data


def _lmdb_row_to_data(row) -> Data:
    data = Data(
        pos=torch.tensor(row["positions"], dtype=torch.float32),
        z=torch.tensor(row["numbers"], dtype=torch.long),
    )
    row_data = row["data"]
    energy = row_data.get("energy")
    if energy is not None:
        data.energy = torch.tensor(energy, dtype=torch.float32).view(-1)
    forces = row_data.get("forces")
    if forces is not None:
        data.forces = torch.tensor(forces, dtype=torch.float32)
    return data


def row_to_data(row, data_format: str) -> Data:
    return _ase_row_to_data(row) if data_format == "ase" else _lmdb_row_to_data(row)


def collect_gt_labels(
    trajectories: Dict, data_format: str
) -> Dict[Any, Dict[str, list]]:
    gt: Dict[Any, Dict[str, list]] = {}
    for conf_id in tqdm(trajectories, desc="Collect GT labels"):
        energies, forces = [], []
        for conf in trajectories[conf_id]:
            row_data = conf["data"] if data_format == "lmdb" else conf["data"]
            energies.append(row_data["energy"][0])
            forces.append(row_data["forces"])
        gt[conf_id] = {"energies": energies, "forces": forces}
    return gt


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------


def strip_prefix(state_dict: dict, prefix: str = "module.nnp.") -> dict:
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


def load_model(
    cfg, checkpoint: Path, device: torch.device, has_prefix: bool = True
) -> torch.nn.Module:
    model = instantiate(cfg).to(device)
    model.eval()
    weights = torch.load(str(checkpoint), map_location=device, weights_only=False)
    if has_prefix:
        weights = strip_prefix(weights)
    model.load_state_dict(weights)
    return model


def load_models(
    model_config: Path,
    baseline_checkpoint: Path,
    oracle_checkpoint: Path,
    online_device: torch.device,
    neural_device: torch.device,
    online_has_prefix: bool,
    oracle_has_prefix: bool,
    data_format: str,
):
    cfg = OmegaConf.load(str(model_config))
    if data_format == "lmdb":
        # lmdb scripts historically used load_checkpoint_with_remapping for baseline
        online_model = instantiate(cfg).to(online_device)
        online_model.eval()
        load_checkpoint_with_remapping(
            online_model, str(baseline_checkpoint), map_location=online_device
        )
        oracle_model = instantiate(cfg).to(neural_device)
        oracle_model.eval()
        oracle_model.load_state_dict(
            torch.load(
                str(oracle_checkpoint), map_location=neural_device, weights_only=False
            )
        )
    else:
        online_model = load_model(
            cfg, baseline_checkpoint, online_device, has_prefix=online_has_prefix
        )
        oracle_model = load_model(
            cfg, oracle_checkpoint, neural_device, has_prefix=oracle_has_prefix
        )
    return online_model, oracle_model


# ---------------------------------------------------------------------------
# Trajectory evaluation
# ---------------------------------------------------------------------------


def evaluate_trajectories(
    trajectories: Dict,
    nnp: torch.nn.Module,
    *,
    mini_batch_size: int,
    device: torch.device,
    data_format: str,
    progress_desc: str = "Eval",
    progress_disable: bool = False,
) -> Dict[Any, Dict[str, List[np.ndarray]]]:
    nnp.eval()
    nnp.to(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    predictions: Dict[Any, Dict[str, List[np.ndarray]]] = {}
    for conf_id in tqdm(
        list(trajectories), desc=progress_desc, leave=False, disable=progress_disable
    ):
        predictions[conf_id] = {"energies": [], "forces": []}
        confs = trajectories[conf_id]
        for start in range(0, len(confs), mini_batch_size):
            batch = Batch.from_data_list(
                [
                    row_to_data(c, data_format)
                    for c in confs[start : start + mini_batch_size]
                ]
            ).to(device)
            n_atoms = (batch.ptr[1:] - batch.ptr[:-1]).tolist()
            pred_e, pred_f = nnp(batch)
            predictions[conf_id]["energies"].extend(
                pred_e.detach().cpu().numpy().tolist()
            )
            predictions[conf_id]["forces"].extend(
                f.numpy() for f in torch.split(pred_f.detach().cpu(), n_atoms)
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return predictions


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def _per_atom_force_metrics(
    f_online: np.ndarray, f_oracle: np.ndarray
) -> Dict[str, np.ndarray]:
    diff = f_oracle - f_online
    norm_online = np.linalg.norm(f_online, axis=1)
    norm_oracle = np.linalg.norm(f_oracle, axis=1)
    return {
        "force_error_norm": np.linalg.norm(diff, axis=1),
        "force_abs_error": np.abs(diff).mean(axis=1),
        "force_squared_error": (diff**2).mean(axis=1),
        "force_mag_diff": np.abs(norm_oracle - norm_online),
        "force_cosine_similarity": (f_online * f_oracle).sum(axis=1)
        / (norm_online * norm_oracle + EPS),
    }


def _gini(values: np.ndarray) -> float:
    v = np.sort(np.abs(values))
    n = len(v)
    if n == 0 or v.sum() < EPS:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * (idx * v).sum() / (n * v.sum())) - (n + 1.0) / n)


def _aggregate(values: np.ndarray) -> Dict[str, float]:
    return {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
        "std": float(np.std(values)),
        "gini": _gini(values),
    }


def calculate_metrics(
    trajectories: Dict,
    gt_labels: Dict,
    online_preds: Dict,
    oracle_preds: Dict,
    feature_specs: List[Dict[str, Any]],
) -> Dict[str, np.ndarray]:
    """Compute per-state metrics and return as flat dict of 1-D arrays.

    Always includes ground-truth metrics (gt_force_mae, gt_energy_mae,
    online_force_norm_mean). Disagreement features are defined by feature_specs.
    """
    records: Dict[str, list] = defaultdict(list)

    for conf_id in trajectories:
        for i in range(len(trajectories[conf_id])):
            conf = trajectories[conf_id][i]
            records["trajectory_step"].append(
                conf.get("iteration", 0)
                if isinstance(conf, dict)
                else getattr(conf, "iteration", 0)
            )

            f_online = np.asarray(online_preds[conf_id]["forces"][i])
            f_oracle = np.asarray(oracle_preds[conf_id]["forces"][i])
            f_true = np.asarray(gt_labels[conf_id]["forces"][i])
            e_online = online_preds[conf_id]["energies"][i]
            e_oracle = oracle_preds[conf_id]["energies"][i]
            e_true = gt_labels[conf_id]["energies"][i]
            n_atoms = f_true.shape[0]

            # Ground-truth metrics
            records["gt_force_mae"].append(float(np.abs(f_online - f_true).mean()))
            records["gt_energy_mae"].append(float(abs(e_online - e_true)))
            norm_online = np.linalg.norm(f_online, axis=1)
            norm_true = np.linalg.norm(f_true, axis=1)
            records["online_force_norm_mean"].append(float(norm_online.mean()))
            gt_cos = (f_online * f_true).sum(axis=1) / (norm_online * norm_true + EPS)
            records["gt_cosine_similarity_mean"].append(float(gt_cos.mean()))

            # Config-driven disagreement features
            atom_metrics = _per_atom_force_metrics(f_online, f_oracle)
            mean_online_norm = float(norm_online.mean()) + EPS

            for spec in feature_specs:
                output_name = spec["output_name"]
                feature_name = spec["feature_name"]
                aggregation = spec["aggregation"]

                # Scalar / relative features
                if feature_name == "energy_abs_diff":
                    records[output_name].append(float(abs(e_oracle - e_online)))
                    continue
                if feature_name == "energy_abs_diff_per_atom":
                    records[output_name].append(
                        float(abs(e_oracle - e_online)) / n_atoms
                    )
                    continue
                if feature_name == "online_force_norm_mean":
                    records[output_name].append(float(norm_online.mean()))
                    continue
                if feature_name == "relative_force_abs_error":
                    records[output_name].append(
                        float(atom_metrics["force_abs_error"].mean()) / mean_online_norm
                    )
                    continue
                if feature_name == "relative_force_squared_error":
                    records[output_name].append(
                        float(atom_metrics["force_squared_error"].mean())
                        / mean_online_norm
                    )
                    continue
                if feature_name == "relative_force_error_norm":
                    records[output_name].append(
                        float(atom_metrics["force_error_norm"].mean())
                        / mean_online_norm
                    )
                    continue
                if feature_name == "relative_force_mag_diff":
                    records[output_name].append(
                        float(atom_metrics["force_mag_diff"].mean()) / mean_online_norm
                    )
                    continue

                # Per-atom force features with aggregation
                if feature_name not in atom_metrics:
                    raise ValueError(
                        f"Unknown feature_name '{feature_name}' in features config."
                    )
                agg = _aggregate(atom_metrics[feature_name])
                if aggregation not in agg:
                    raise ValueError(
                        f"Unknown aggregation '{aggregation}' for feature '{feature_name}'."
                    )
                records[output_name].append(agg[aggregation])

    return {k: np.array(v) for k, v in records.items()}


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


def save_results(metrics: Dict[str, np.ndarray], run_dir: Path) -> None:
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    np.savez(metrics_dir / "metrics.npz", **metrics)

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

    print(f"Outputs written to {run_dir.resolve()}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()

    def _dev(name: str) -> torch.device:
        if name.startswith("cuda") and not torch.cuda.is_available():
            raise SystemExit(f"CUDA device '{name}' requested but unavailable.")
        return torch.device(name)

    base_device = _dev(args.device)
    online_device = _dev(args.online_device) if args.online_device else base_device
    neural_device = _dev(args.neural_device) if args.neural_device else base_device

    feature_specs = load_feature_specs(args.features_config)

    trajectories = load_trajectories(args.trajectories_db, args.data_format)
    gt_labels = collect_gt_labels(trajectories, args.data_format)

    run_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    online_has_prefix = args.online_has_prefix and not args.no_online_prefix
    print(
        f"Baseline: {args.baseline_checkpoint} [{online_device}]"
        f" (prefix={online_has_prefix})\n"
        f"Oracle:   {args.neural_oracle_checkpoint} [{neural_device}]"
        f" (prefix={args.oracle_has_prefix})\n"
        f"Format:   {args.data_format}"
    )

    online_model, oracle_model = load_models(
        args.model_config,
        args.baseline_checkpoint,
        args.neural_oracle_checkpoint,
        online_device,
        neural_device,
        online_has_prefix,
        args.oracle_has_prefix,
        args.data_format,
    )

    use_parallel = args.parallel_eval or (online_device != neural_device)
    eval_kw = dict(mini_batch_size=args.mini_batch_size, data_format=args.data_format)

    if use_parallel:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_online = pool.submit(
                evaluate_trajectories,
                trajectories,
                online_model,
                device=online_device,
                progress_desc="Baseline",
                **eval_kw,
            )
            fut_oracle = pool.submit(
                evaluate_trajectories,
                trajectories,
                oracle_model,
                device=neural_device,
                progress_disable=True,
                **eval_kw,
            )
            online_preds = fut_online.result()
            oracle_preds = fut_oracle.result()
    else:
        online_preds = evaluate_trajectories(
            trajectories,
            online_model,
            device=online_device,
            progress_desc="Baseline",
            **eval_kw,
        )
        oracle_preds = evaluate_trajectories(
            trajectories,
            oracle_model,
            device=neural_device,
            progress_desc="Oracle",
            **eval_kw,
        )

    del online_model, oracle_model
    if torch.cuda.is_available():
        for dev in {online_device, neural_device}:
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()

    metrics = calculate_metrics(
        trajectories, gt_labels, online_preds, oracle_preds, feature_specs
    )
    save_results(metrics, run_dir)


if __name__ == "__main__":
    main()
