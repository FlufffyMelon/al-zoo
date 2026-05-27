#!/usr/bin/env python
"""
Compute per-conformation uncertainty estimates from a trained NNP on an LMDB dataset.

Supports three architecture types:
  ensemble         — multiple baseline checkpoints; uncertainty = variance across members
  mve              — Mean Variance Estimation; outputs learned per-atom variance
  deep_evidential  — Deep Evidential Regression; outputs aleatoric & epistemic uncertainty

The script reads every field the LMDB trajectory format provides:
  • Trajectory metadata (top-level keys): moses_id, conformation_id, iteration
  • GT labels (data dict): energy, forces, charges, optimal_energy

Output CSV name: uncertainty_{arch_type}_{db_stem}.csv

Examples
--------
# Ensemble (discovers full_cp_epoch_500_nnp_1, full_cp_epoch_500_nnp_2, …)
python compute_uncertainty.py \\
    --checkpoint /path/to/full_cp_epoch_500_nnp \\
    --db_path /path/to/test_trajectories.lmdb \\
    --model_config configs/model/dimenetplusplus_oc.yaml \\
    --arch_type ensemble

# MVE
python compute_uncertainty.py \\
    --checkpoint /path/to/full_cp_epoch_500_nnp \\
    --db_path /path/to/test_trajectories.lmdb \\
    --model_config configs/model/dimenetplusplus_mve.yaml \\
    --arch_type mve

# Deep Evidential
python compute_uncertainty.py \\
    --checkpoint /path/to/full_cp_epoch_500_nnp \\
    --db_path /path/to/test_trajectories.lmdb \\
    --model_config configs/model/dimenetplusplus_deep_evidential.yaml \\
    --arch_type deep_evidential
"""

import argparse
import importlib
import os
import sys
import zlib
from pathlib import Path

import lmdb
import numpy as np
import orjson
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def instantiate(cfg):
    """Minimal drop-in for hydra.utils.instantiate — avoids Hydra's Python 3.11 bug."""
    cfg_dict = {k: v for k, v in cfg.items() if k != "_target_"}
    target = cfg["_target_"]
    module_path, class_name = target.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_path), class_name)
    return cls(**cfg_dict)

def load_checkpoint_with_remapping(model, checkpoint_path, map_location=None, verbose=True):
    """Load checkpoint, stripping 'nnp.' / 'module.nnp.' key prefixes saved by GOLFTrainer."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

    model_state = model.state_dict()
    new_state_dict, missing_keys = {}, []
    for key in model_state:
        if f"nnp.{key}" in state_dict:
            new_state_dict[key] = state_dict[f"nnp.{key}"]
        elif f"module.nnp.{key}" in state_dict:
            new_state_dict[key] = state_dict[f"module.nnp.{key}"]
        else:
            missing_keys.append(key)

    if verbose:
        print(f"Loaded checkpoint from {checkpoint_path}")
        if missing_keys:
            print(f"Warning: {len(missing_keys)} keys not found in checkpoint")
        print(f"Mapped {len(new_state_dict)}/{len(model_state)} keys")

    model.load_state_dict(new_state_dict, strict=False)
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Compute per-conformation uncertainty from a trained NNP",
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint path. For ensemble: base path (script discovers _1, _2, …)",
    )
    p.add_argument("--db_path", required=True, help="Path to LMDB eval dataset")
    p.add_argument(
        "--model_config",
        required=True,
        help="Model YAML config (e.g. configs/model/dimenetplusplus_mve.yaml)",
    )
    p.add_argument(
        "--arch_type",
        required=True,
        choices=["ensemble", "mve", "deep_evidential"],
    )
    p.add_argument("--device", type=int, default=0, help="CUDA device index")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--output_dir", default=".", help="Directory for output CSV")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _to_float(v):
    """Coerce LMDB scalar/list/array to Python float."""
    if v is None:
        return None
    if isinstance(v, list):
        return float(v[0])
    if isinstance(v, np.ndarray):
        return float(v.item())
    return float(v)


def load_lmdb_conformations(db_path):
    """Load all conformations from LMDB.

    Each entry is a dict with keys:
        data          — PyG Data (z, pos, and optionally energy/forces/charges)
        lmdb_index    — sequential LMDB key (1-based)
        moses_id      — molecule id (None if absent)
        conformation_id — conformation id (None if absent)
        iteration     — optimisation step (None if absent)
        smiles        — SMILES string
        gt_energy     — float or None
        gt_forces     — (N, 3) CPU tensor or None
        gt_charges    — (N,) CPU tensor or None
        optimal_energy — float or None
    """
    env = lmdb.open(
        db_path,
        map_size=1 << 40,
        subdir=False,
        meminit=False,
        map_async=True,
        readonly=True,
        lock=False,
    )
    txn = env.begin(write=False)

    raw = txn.get("db_length".encode("ascii"))
    db_len = orjson.loads(zlib.decompress(raw)) if raw else env.stat()["entries"]

    conformations = []
    for idx in range(1, db_len + 1):
        raw = txn.get(f"{idx}".encode("ascii"))
        if raw is None:
            continue
        rec = orjson.loads(zlib.decompress(raw))

        pyg = Data(
            z=torch.tensor(rec["numbers"], dtype=torch.long),
            pos=torch.tensor(rec["positions"], dtype=torch.float),
        )
        if "cell" in rec:
            pyg.cell = torch.tensor(rec["cell"], dtype=torch.float)

        d = rec.get("data", {})

        gt_energy = _to_float(d.get("energy") or d.get("initial_energy"))
        if gt_energy is not None:
            pyg.energy = torch.tensor([gt_energy], dtype=torch.float)

        gt_forces = None
        if d.get("forces") is not None:
            gt_forces = torch.tensor(
                np.array(d["forces"]).reshape(-1, 3), dtype=torch.float
            )
            pyg.forces = gt_forces

        gt_charges = None
        if d.get("charges") is not None:
            gt_charges = torch.tensor(d["charges"], dtype=torch.float)
            pyg.charges = gt_charges

        optimal_energy = _to_float(d.get("optimal_energy"))

        conformations.append(
            {
                "data": pyg,
                "lmdb_index": idx,
                "moses_id": rec.get("moses_id"),
                "conformation_id": rec.get("conformation_id"),
                "iteration": rec.get("iteration"),
                "smiles": rec.get("smiles", ""),
                "gt_energy": gt_energy,
                "gt_forces": gt_forces,
                "gt_charges": gt_charges,
                "optimal_energy": optimal_energy,
            }
        )

    env.close()
    print(f"Loaded {len(conformations)} conformations from {db_path}")
    return conformations


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def create_model(config_path):
    cfg = OmegaConf.load(config_path)
    return instantiate(cfg)


def load_model(config_path, checkpoint_path, device):
    model = create_model(config_path)
    load_checkpoint_with_remapping(model, checkpoint_path, map_location=device)
    return model.to(device).eval()


def discover_ensemble_checkpoints(base_path):
    cps = []
    i = 1
    while os.path.exists(f"{base_path}_{i}"):
        cps.append(f"{base_path}_{i}")
        i += 1
    if not cps:
        raise FileNotFoundError(f"No ensemble checkpoints found at {base_path}_*")
    return cps


# ---------------------------------------------------------------------------
# Shared per-conformation helpers
# ---------------------------------------------------------------------------

def _base_row(conf):
    """Fields common to all architectures."""
    gt_f = conf["gt_forces"]
    gt_fn_mean = gt_f.norm(dim=-1).mean().item() if gt_f is not None else None
    gt_fn_max  = gt_f.norm(dim=-1).max().item()  if gt_f is not None else None
    return {
        "lmdb_index":     conf["lmdb_index"],
        "moses_id":       conf["moses_id"],
        "conformation_id": conf["conformation_id"],
        "iteration":      conf["iteration"],
        "smiles":         conf["smiles"],
        "gt_energy":      conf["gt_energy"],
        "gt_forces_norm_mean": gt_fn_mean,
        "gt_forces_norm_max":  gt_fn_max,
        "optimal_energy": conf["optimal_energy"],
    }


def _forces_mae(pred_f, gt_f):
    """Mean per-atom MAE; None if GT absent."""
    if gt_f is None:
        return None
    return (pred_f - gt_f).abs().mean().item()


def _energy_err(pred_e, gt_e):
    return abs(pred_e - gt_e) if gt_e is not None else None


def _mol_stats(x, batch_idx, n_mols):
    """Per-molecule mean, max, std for a per-atom scalar tensor x."""
    m   = scatter(x,      batch_idx, dim=0, dim_size=n_mols, reduce="mean")
    mx  = scatter(x,      batch_idx, dim=0, dim_size=n_mols, reduce="max")
    m2  = scatter(x ** 2, batch_idx, dim=0, dim_size=n_mols, reduce="mean")
    std = (m2 - m ** 2).clamp(min=0).sqrt()
    return m, mx, std


# ---------------------------------------------------------------------------
# Inference: ensemble
# ---------------------------------------------------------------------------

def run_ensemble(args, conformations):
    checkpoints = discover_ensemble_checkpoints(args.checkpoint)
    device = f"cuda:{args.device}"
    print(f"Ensemble: {len(checkpoints)} members — {checkpoints}")

    models = [load_model(args.model_config, cp, device) for cp in checkpoints]

    rows = []
    with torch.no_grad():
        for start in tqdm(range(0, len(conformations), args.batch_size)):
            chunk = conformations[start : start + args.batch_size]
            batch = Batch.from_data_list([c["data"] for c in chunk]).to(device)

            all_e, all_f = [], []
            for m in models:
                e, f = m(batch.clone())
                all_e.append(e.detach().cpu())
                all_f.append(f.detach().cpu())

            # E: (n_models, n_mols)   F: (n_models, n_atoms_total, 3)
            E = torch.stack(all_e)
            F = torch.stack(all_f)

            e_mean = E.mean(0)
            e_std  = E.std(0)
            f_mean = F.mean(0)   # mean predicted forces, (n_atoms_total, 3)
            f_std  = F.std(0)    # per-atom, per-component
            f_var  = F.var(0)

            batch_idx = batch.batch.cpu()
            n_mols = batch.num_graphs

            # Per-atom force std norms for each model -> uncertainty on force vectors
            f_std_norm = f_std.norm(dim=-1)          # (n_atoms_total,)
            f_std_mean_mol, f_std_max_mol, _ = _mol_stats(f_std_norm, batch_idx, n_mols)
            f_var_mean_mol, _, _ = _mol_stats(f_var.mean(dim=-1), batch_idx, n_mols)

            for mi, conf in enumerate(chunk):
                mask = batch_idx == mi
                pred_e  = e_mean[mi].item()
                f_mi    = f_mean[mask]   # (N_atoms, 3)
                gt_f    = conf["gt_forces"]

                fn_mean = f_mi.norm(dim=-1).mean().item()
                fn_max  = f_mi.norm(dim=-1).max().item()

                row = _base_row(conf)
                row.update(
                    {
                        "energy_mean":         pred_e,
                        "energy_std":          e_std[mi].item(),
                        "energy_error":        _energy_err(pred_e, conf["gt_energy"]),
                        "pred_forces_norm_mean": fn_mean,
                        "pred_forces_norm_max":  fn_max,
                        "forces_std_mean":     f_std_mean_mol[mi].item(),
                        "forces_std_max":      f_std_max_mol[mi].item(),
                        "forces_var_mean":     f_var_mean_mol[mi].item(),
                        "forces_mae":          _forces_mae(f_mi, gt_f),
                    }
                )
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Inference: MVE
# ---------------------------------------------------------------------------

def run_mve(args, conformations):
    device = f"cuda:{args.device}"
    model = load_model(args.model_config, args.checkpoint, device)

    rows = []
    with torch.no_grad():
        for start in tqdm(range(0, len(conformations), args.batch_size)):
            chunk = conformations[start : start + args.batch_size]
            batch = Batch.from_data_list([c["data"] for c in chunk]).to(device)

            energy, forces, energy_var, force_var = model(batch)

            energy     = energy.detach().cpu()
            forces     = forces.detach().cpu()
            energy_var = energy_var.detach().cpu()   # (n_atoms_total,)
            force_var  = force_var.detach().cpu()    # (n_atoms_total,)

            batch_idx = batch.batch.cpu()
            n_mols = batch.num_graphs

            e_var_mol,  _, _  = _mol_stats(energy_var, batch_idx, n_mols)
            # energy_var is per-atom contribution; sum to get per-molecule
            e_var_mol_sum = scatter(
                energy_var, batch_idx, dim=0, dim_size=n_mols, reduce="sum"
            )
            fv_mean, fv_max, fv_std = _mol_stats(force_var, batch_idx, n_mols)

            for mi, conf in enumerate(chunk):
                mask   = batch_idx == mi
                pred_e = energy[mi].item()
                f_mi   = forces[mask]
                gt_f   = conf["gt_forces"]

                row = _base_row(conf)
                row.update(
                    {
                        "energy":              pred_e,
                        "energy_error":        _energy_err(pred_e, conf["gt_energy"]),
                        "energy_variance_sum": e_var_mol_sum[mi].item(),
                        "energy_variance_mean": e_var_mol[mi].item(),
                        "pred_forces_norm_mean": f_mi.norm(dim=-1).mean().item(),
                        "pred_forces_norm_max":  f_mi.norm(dim=-1).max().item(),
                        "force_variance_mean": fv_mean[mi].item(),
                        "force_variance_max":  fv_max[mi].item(),
                        "force_variance_std":  fv_std[mi].item(),
                        "forces_mae":          _forces_mae(f_mi, gt_f),
                    }
                )
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Inference: Deep Evidential
# ---------------------------------------------------------------------------

def run_deep_evidential(args, conformations):
    device = f"cuda:{args.device}"
    model = load_model(args.model_config, args.checkpoint, device)

    rows = []
    with torch.no_grad():
        for start in tqdm(range(0, len(conformations), args.batch_size)):
            chunk = conformations[start : start + args.batch_size]
            batch = Batch.from_data_list([c["data"] for c in chunk]).to(device)

            energy, forces, nu, alpha, beta = model(batch)

            energy = energy.detach().cpu()
            forces = forces.detach().cpu()
            nu     = nu.detach().cpu()
            alpha  = alpha.detach().cpu()
            beta   = beta.detach().cpu()

            aleatoric = beta / (alpha - 1 + 1e-8)
            epistemic = beta / (nu * (alpha - 1) + 1e-8)

            batch_idx = batch.batch.cpu()
            n_mols = batch.num_graphs

            al_mean, al_max, al_std = _mol_stats(aleatoric, batch_idx, n_mols)
            ep_mean, ep_max, ep_std = _mol_stats(epistemic, batch_idx, n_mols)
            nu_mean,  _, _ = _mol_stats(nu,    batch_idx, n_mols)
            al_mean2, _, _ = _mol_stats(alpha, batch_idx, n_mols)
            be_mean,  _, _ = _mol_stats(beta,  batch_idx, n_mols)

            for mi, conf in enumerate(chunk):
                mask   = batch_idx == mi
                pred_e = energy[mi].item()
                f_mi   = forces[mask]
                gt_f   = conf["gt_forces"]

                row = _base_row(conf)
                row.update(
                    {
                        "energy":              pred_e,
                        "energy_error":        _energy_err(pred_e, conf["gt_energy"]),
                        "pred_forces_norm_mean": f_mi.norm(dim=-1).mean().item(),
                        "pred_forces_norm_max":  f_mi.norm(dim=-1).max().item(),
                        "aleatoric_mean":      al_mean[mi].item(),
                        "aleatoric_max":       al_max[mi].item(),
                        "aleatoric_std":       al_std[mi].item(),
                        "epistemic_mean":      ep_mean[mi].item(),
                        "epistemic_max":       ep_max[mi].item(),
                        "epistemic_std":       ep_std[mi].item(),
                        "nu_mean":             nu_mean[mi].item(),
                        "alpha_mean":          al_mean2[mi].item(),
                        "beta_mean":           be_mean[mi].item(),
                        "forces_mae":          _forces_mae(f_mi, gt_f),
                    }
                )
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

UNCERTAINTY_COLUMNS = {
    "ensemble": ["energy_std", "forces_std_mean", "forces_var_mean"],
    "mve": ["energy_variance_sum", "force_variance_mean", "force_variance_max"],
    "deep_evidential": [
        "aleatoric_mean", "aleatoric_max",
        "epistemic_mean", "epistemic_max",
    ],
}


def print_summary(df, arch_type):
    print("\n" + "=" * 65)
    print(f"  Uncertainty summary — {arch_type}  ({len(df)} conformations)")
    print("=" * 65)
    for col in UNCERTAINTY_COLUMNS[arch_type]:
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        print(f"  {col}:")
        print(f"    mean     = {vals.mean():.6f}")
        print(f"    variance = {vals.var():.6f}")
        print(f"    std      = {vals.std():.6f}")
        print(f"    min/max  = {vals.min():.6f} / {vals.max():.6f}")
    for extra in ["energy_error", "forces_mae"]:
        if extra in df.columns:
            vals = df[extra].dropna()
            if len(vals):
                print(f"  {extra}: mean={vals.mean():.6f}  std={vals.std():.6f}")
    print("=" * 65)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    conformations = load_lmdb_conformations(args.db_path)

    if args.arch_type == "ensemble":
        results = run_ensemble(args, conformations)
    elif args.arch_type == "mve":
        results = run_mve(args, conformations)
    else:
        results = run_deep_evidential(args, conformations)

    df = pd.DataFrame(results)
    print_summary(df, args.arch_type)

    os.makedirs(args.output_dir, exist_ok=True)
    db_stem = Path(args.db_path).stem
    csv_name = f"uncertainty_{args.arch_type}_{db_stem}.csv"
    csv_path = os.path.join(args.output_dir, csv_name)
    df.to_csv(csv_path, index=False)
    print(f"\nSaved {len(df)} rows → {csv_path}")
    print("Columns:", list(df.columns))


if __name__ == "__main__":
    main()
