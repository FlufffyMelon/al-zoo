"""Offline LLPR fit + calibration + uncertainty-quality evaluation.

Takes a *plain* trained DimeNet++ checkpoint, attaches an LLPR (Last Layer
Prediction Rigidity) head to it, and:

  1. Builds the last-layer covariance from N train configurations.
  2. Computes the (auto-regularised) Cholesky factor.
  3. Calibrates the multiplier alpha on the SAME N train configurations.
  4. Evaluates uncertainty quality on a held-out test set:
       - all correlation coefficients (Pearson, Spearman, Kendall) between the
         predicted energy uncertainty sigma and the true absolute energy error;
       - calibration quality: bin points and measure how well sigma^2 tracks the
         mean squared error (slope + <MSE>/<sigma^2> ratio);
       - a two-panel figure (abs-error-vs-sigma scatter + MSE-vs-sigma^2
         reliability) mirroring the standard LLPR calibration plot.

All outputs (calibrated checkpoint, metrics.json, figure, raw arrays) are
written to --output-dir.

This is a standalone offline tool — it does NOT touch the active-learning loop.
The LLPR math lives in GOLF/models/dimenetplusplus_llpr.py (adapted from the
metatensor/metatrain repository).
"""
import argparse
import json
import os
import zlib
from typing import List, Optional

import lmdb
import numpy as np
import orjson
import torch
from torch_geometric.data import Batch, Data

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from GOLF.models import DimeNetPlusPlusLLPR  # noqa: E402
from GOLF.utils.training_utils import load_checkpoint_with_remapping  # noqa: E402

EV_TO_MEV = 1000.0


# --------------------------------------------------------------------------- #
# Data loading (direct LMDB reader — avoids materialising the whole 1.8 GB     #
# train set the way LMDBInMemoryDataset would).                                #
# --------------------------------------------------------------------------- #
def _open_lmdb(db_path: str):
    env = lmdb.open(
        db_path, map_size=1 << 40, subdir=False, readonly=True, lock=False,
        meminit=False, max_readers=512,
    )
    return env


def _db_length(txn, env) -> int:
    raw = txn.get("db_length".encode("ascii"))
    if raw is None:
        return env.stat()["entries"]
    return orjson.loads(zlib.decompress(raw))


def _decode_entry(txn, idx: int) -> Optional[Data]:
    raw = txn.get(f"{idx}".encode("ascii"))
    if raw is None:
        return None
    d = orjson.loads(zlib.decompress(raw))
    data = Data(
        z=torch.tensor(d["numbers"], dtype=torch.long),
        pos=torch.tensor(d["positions"], dtype=torch.float),
        id=torch.tensor([idx], dtype=torch.long),
    )
    energy = d["data"].get("energy") or d["data"].get("initial_energy")
    if isinstance(energy, list):
        energy = energy[0]
    data.energy = torch.tensor([float(energy)], dtype=torch.float)
    if "iteration" in d:
        data.iteration = torch.tensor([int(d["iteration"])], dtype=torch.long)
    forces = d["data"].get("forces")
    if forces is not None:
        data.forces = torch.tensor(
            np.array(forces).reshape(-1, 3), dtype=torch.float
        )
    return data


def read_lmdb(db_path: str, indices: Optional[np.ndarray] = None) -> List[Data]:
    """Read entries (1-based indices) from an LMDB into a list of Data.

    If indices is None, reads every entry.
    """
    env = _open_lmdb(db_path)
    with env.begin(write=False) as txn:
        n = _db_length(txn, env)
        if indices is None:
            indices = np.arange(1, n + 1)
        out = []
        for idx in indices:
            entry = _decode_entry(txn, int(idx))
            if entry is not None:
                out.append(entry)
    env.close()
    return out


def _eval_indices(db_path: str, args, rng) -> Optional[np.ndarray]:
    """1-based indices to evaluate on, or None for the whole database."""
    if args.max_eval_samples <= 0:
        return None
    env = _open_lmdb(db_path)
    with env.begin() as txn:
        n = _db_length(txn, env)
    env.close()
    if n <= args.max_eval_samples:
        return None
    return np.sort(rng.choice(n, size=args.max_eval_samples, replace=False)) + 1


def _iter_batches(samples: List[Data], batch_size: int, device):
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        yield Batch.from_data_list(chunk).to(device)


# --------------------------------------------------------------------------- #
# LLPR fit                                                                     #
# --------------------------------------------------------------------------- #
def build_model(args, device) -> DimeNetPlusPlusLLPR:
    model = DimeNetPlusPlusLLPR(
        node_latent_dim=args.node_latent_dim,
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
        int_emb_size=args.int_emb_size,
        basis_emb_size=args.basis_emb_size,
        out_emb_channels=args.out_emb_channels,
        num_spherical=args.num_spherical,
        num_radial=args.num_radial,
        envelope_exponent=args.envelope_exponent,
        num_before_skip=args.num_before_skip,
        num_after_skip=args.num_after_skip,
        num_output_layers=args.num_output_layers,
        cutoff=args.cutoff,
        regress_forces=True,
        use_pbc=False,
        otf_graph=True,
    )
    load_checkpoint_with_remapping(model, args.checkpoint, map_location="cpu")
    return model.to(device).eval()


@torch.no_grad()
def fit_covariance(model, train_samples, batch_size, device):
    """Accumulate the energy covariance C_E over the training split."""
    model.reset_covariance()
    for batch in _iter_batches(train_samples, batch_size, device):
        model.accumulate_covariance(batch)
    model.finalize_covariance(distributed=False)


@torch.no_grad()
def _predict_energy_sigma(model, batch):
    """Return (pred_energy, sigma) for one batch, no force autograd."""
    energy = model._forward(batch).detach()
    sigma = model._compute_uncertainty(model._last_f, model._last_batch).detach()
    return energy, sigma


def calibrate_alpha(model, train_samples, batch_size, device, method):
    model.reset_multiplier()  # alpha = 1 -> raw sigma
    residuals, sigmas = [], []
    for batch in _iter_batches(train_samples, batch_size, device):
        energy, sigma = _predict_energy_sigma(model, batch)
        residuals.append((energy - batch.energy).cpu())
        sigmas.append(sigma.cpu())
    residuals = torch.cat(residuals)
    sigmas = torch.cat(sigmas)
    model.calibrate_multiplier(residuals, sigmas, method=method)
    return float(model.ll_multiplier.item())


# --------------------------------------------------------------------------- #
# Evaluation                                                                   #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, test_samples, batch_size, device):
    """Return per-molecule arrays: sigma, abs_err, n_atoms, iteration."""
    sigma_all, abs_err_all, n_atoms_all, iter_all = [], [], [], []
    for batch in _iter_batches(test_samples, batch_size, device):
        energy, sigma = _predict_energy_sigma(model, batch)
        abs_err = (energy - batch.energy).abs().cpu().numpy()
        n_atoms = np.bincount(batch.batch.cpu().numpy())
        sigma_all.append(sigma.cpu().numpy())
        abs_err_all.append(abs_err)
        n_atoms_all.append(n_atoms)
        if hasattr(batch, "iteration"):
            iter_all.append(batch.iteration.cpu().numpy())
    return (
        np.concatenate(sigma_all),
        np.concatenate(abs_err_all),
        np.concatenate(n_atoms_all).astype(np.float64),
        np.concatenate(iter_all) if iter_all else None,
    )


def _correlations(x, y):
    from scipy import stats
    return {
        "pearson": float(stats.pearsonr(x, y)[0]),
        "spearman": float(stats.spearmanr(x, y)[0]),
        "kendall": float(stats.kendalltau(x, y)[0]),
    }


def _equal_count_bins(values, n_bins):
    """Return bin edges giving ~equal counts per bin (by quantiles)."""
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(values, qs)
    edges[0] -= 1e-12
    edges[-1] += 1e-12
    return np.unique(edges)


def reliability(sigma_pa, abs_err_pa, n_bins):
    """Bin by sigma^2; per bin return mean sigma^2 and mean squared error.

    Returns (bin_sigma2, bin_mse, slope, ratio).
    """
    var_pa = sigma_pa ** 2
    err2_pa = abs_err_pa ** 2
    edges = _equal_count_bins(var_pa, n_bins)
    idx = np.digitize(var_pa, edges[1:-1])
    bin_sigma2, bin_mse = [], []
    for b in range(idx.max() + 1):
        mask = idx == b
        if mask.sum() < 2:
            continue
        bin_sigma2.append(var_pa[mask].mean())
        bin_mse.append(err2_pa[mask].mean())
    bin_sigma2 = np.array(bin_sigma2)
    bin_mse = np.array(bin_mse)
    # Slope of MSE vs sigma^2 through the binned points (least squares, intercept
    # free). Ideal calibration -> slope 1.
    slope = float(np.polyfit(bin_sigma2, bin_mse, 1)[0])
    ratio = float(err2_pa.mean() / var_pa.mean())
    return bin_sigma2, bin_mse, slope, ratio


def error_binned_sigma(sigma_pa, abs_err_pa, n_bins):
    """Bin by |error| (user-requested view): mean |error| vs mean sigma per bin,
    plus the slope of mean-sigma vs mean-|error| (ideal 1)."""
    edges = _equal_count_bins(abs_err_pa, n_bins)
    idx = np.digitize(abs_err_pa, edges[1:-1])
    bin_err, bin_sigma = [], []
    for b in range(idx.max() + 1):
        mask = idx == b
        if mask.sum() < 2:
            continue
        bin_err.append(abs_err_pa[mask].mean())
        bin_sigma.append(sigma_pa[mask].mean())
    bin_err = np.array(bin_err)
    bin_sigma = np.array(bin_sigma)
    slope = float(np.polyfit(bin_err, bin_sigma, 1)[0])
    return bin_err, bin_sigma, slope


# --------------------------------------------------------------------------- #
# Plot                                                                         #
# --------------------------------------------------------------------------- #
def make_figure(sigma_pa, abs_err_pa, corr, bin_sigma2, bin_mse, ratio, out_path,
                unit="meV/atom", var_unit=r"meV$^2$/atom$^2$"):
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 6))

    # Left: absolute error vs estimated sigma (meV/atom), log-log.
    axL.scatter(sigma_pa, abs_err_pa, s=14, alpha=0.4, color="#4878b0",
                edgecolors="none")
    lo = min(sigma_pa.min(), abs_err_pa.min())
    hi = max(sigma_pa.max(), abs_err_pa.max())
    line = np.array([lo, hi])
    axL.plot(line, line, "k-", lw=2, label="y = x")
    for factor, style in [(2, "-"), (5, "--"), (10, ":")]:
        axL.plot(line, line * factor, color="grey", ls=style, lw=1)
        axL.plot(line, line / factor, color="grey", ls=style, lw=1)
    axL.set_xscale("log")
    axL.set_yscale("log")
    axL.set_xlabel(rf"Estimated error $\sigma$ ({unit})")
    axL.set_ylabel(f"Absolute error ({unit})")
    axL.legend(loc="upper left")
    txt = (f"Spearman = {corr['spearman']:.3f}\n"
           f"Pearson = {corr['pearson']:.3f}\n"
           f"Kendall = {corr['kendall']:.3f}")
    axL.text(0.97, 0.03, txt, transform=axL.transAxes, ha="right", va="bottom",
             bbox=dict(boxstyle="round", fc="white", ec="0.6"))

    # Right: MSE vs estimated variance (meV^2/atom^2) per bin, log-log.
    axR.scatter(bin_sigma2, bin_mse, s=60, color="#3a6ea5", edgecolors="k",
                zorder=3)
    lo2 = min(bin_sigma2.min(), bin_mse.min())
    hi2 = max(bin_sigma2.max(), bin_mse.max())
    axR.plot([lo2, hi2], [lo2, hi2], "k-", lw=2, label="y = x")
    axR.set_xscale("log")
    axR.set_yscale("log")
    axR.set_xlabel(rf"Estimated variance $\sigma^2$ ({var_unit})")
    axR.set_ylabel(f"Mean squared error ({var_unit})")
    axR.legend(loc="upper left")
    axR.text(0.97, 0.03, r"$\langle$MSE$\rangle/\langle\sigma^2\rangle$ = "
             f"{ratio:.2f}", transform=axR.transAxes, ha="right", va="bottom",
             bbox=dict(boxstyle="round", fc="white", ec="0.6"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def iteration_profile(iters, sigma_pa, abs_err_pa, n_bins=12):
    """Mean sigma and mean |error| per optimisation-step bin.

    Optimisation trajectories drift away from the training distribution as they
    progress, so this is the epistemic signal the in-distribution test set lacks.
    """
    edges = np.unique(np.quantile(iters, np.linspace(0, 1, n_bins + 1)))
    idx = np.digitize(iters, edges[1:-1])
    rows = []
    for b in range(idx.max() + 1):
        m = idx == b
        if m.sum() < 2:
            continue
        rows.append({
            "iter_mean": float(iters[m].mean()),
            "iter_min": int(iters[m].min()),
            "iter_max": int(iters[m].max()),
            "n": int(m.sum()),
            "sigma_mean": float(sigma_pa[m].mean()),
            "sigma_median": float(np.median(sigma_pa[m])),
            "abs_err_mean": float(abs_err_pa[m].mean()),
        })
    return rows


def run_eval(model, samples, args, device, tag, common):
    """Evaluate uncertainty quality on one dataset; write metrics/figure/arrays."""
    print(f"[llpr] evaluating on {tag} ...")
    sigma, abs_err, n_atoms, iters = evaluate(model, samples,
                                              args.eval_batch_size, device)
    # Per-atom, meV units (matches the reference figure axes).
    sigma_pa = sigma / n_atoms * EV_TO_MEV
    abs_err_pa = abs_err / n_atoms * EV_TO_MEV

    corr_pa = _correlations(sigma_pa, abs_err_pa)
    corr_total = _correlations(sigma * EV_TO_MEV, abs_err * EV_TO_MEV)
    bin_sigma2, bin_mse, slope_mse, ratio = reliability(sigma_pa, abs_err_pa,
                                                        args.n_bins)
    bin_err, bin_sigma, slope_sigma = error_binned_sigma(sigma_pa, abs_err_pa,
                                                         args.n_bins)

    metrics = dict(common)
    metrics.update({
        "dataset": tag,
        "n_test": len(samples),
        "correlations_per_atom": corr_pa,
        "correlations_total_energy": corr_total,
        "calibration": {
            "mse_over_sigma2_ratio": ratio,
            "slope_mse_vs_sigma2": slope_mse,
            "slope_sigma_vs_abserr": slope_sigma,
            "n_bins_used": int(len(bin_sigma2)),
        },
        "test_energy_mae_meV_per_atom": float(abs_err_pa.mean()),
    })
    if iters is not None:
        metrics["iteration_profile"] = iteration_profile(iters, sigma_pa,
                                                         abs_err_pa)

    metrics_path = os.path.join(args.output_dir, f"llpr_metrics_{tag}.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"[llpr] wrote {metrics_path}")

    fig_path = os.path.join(args.output_dir, f"llpr_calibration_{tag}.png")
    make_figure(sigma_pa, abs_err_pa, corr_pa, bin_sigma2, bin_mse, ratio,
                fig_path)
    print(f"[llpr] wrote {fig_path}")

    arrays = dict(
        sigma_per_atom=sigma_pa, abs_err_per_atom=abs_err_pa, n_atoms=n_atoms,
        bin_sigma2=bin_sigma2, bin_mse=bin_mse,
        bin_err=bin_err, bin_sigma=bin_sigma,
    )
    if iters is not None:
        arrays["iteration"] = iters
    np.savez(os.path.join(args.output_dir, f"llpr_eval_arrays_{tag}.npz"),
             **arrays)
    return metrics


# --------------------------------------------------------------------------- #
# Force branch (see docs/llpr_forces.md)                                       #
# --------------------------------------------------------------------------- #
def covariance_spectrum(C: torch.Tensor) -> dict:
    """Eigenvalue diagnostics of a covariance matrix.

    A near-singular covariance makes sigma dominated by null-space noise, which
    is exactly how the first energy-LLPR fit failed, so this is always reported.
    """
    ev = torch.linalg.eigvalsh(0.5 * (C + C.T).to(torch.float64)).cpu().numpy()
    ev_pos = ev[ev > 0]
    return {
        "dim": int(C.shape[0]),
        "rank_tol1e-10": int((ev > ev.max() * 1e-10).sum()),
        "eig_max": float(ev.max()),
        "eig_min": float(ev.min()),
        "eig_min_positive": float(ev_pos.min()) if ev_pos.size else 0.0,
        "condition_number": float(ev.max() / ev_pos.min()) if ev_pos.size else float("inf"),
    }


def fit_force_covariance(model, samples, batch_size, device, chunk_size):
    """Accumulate the force covariance C_F over the training split."""
    model.reset_force_covariance()
    for batch in _iter_batches(samples, batch_size, device):
        model.accumulate_force_covariance(batch, chunk_size=chunk_size)
    model.finalize_force_covariance(distributed=False)


def _predict_forces_sigma(model, batch, chunk_size):
    """Return (predicted forces, per-component sigma) for one batch."""
    _, forces, sigma = model.predict_with_force_uncertainty(batch, chunk_size)
    return forces, sigma


def calibrate_alpha_forces(model, samples, batch_size, device, method,
                           chunk_size):
    model.reset_force_multiplier()  # alpha_F = 1 -> raw sigma
    residuals, sigmas = [], []
    for batch in _iter_batches(samples, batch_size, device):
        forces, sigma = _predict_forces_sigma(model, batch, chunk_size)
        residuals.append((forces - batch.forces).reshape(-1).cpu())
        sigmas.append(sigma.reshape(-1).cpu())
    model.calibrate_force_multiplier(
        torch.cat(residuals), torch.cat(sigmas), method=method, distributed=False
    )
    return float(model.ll_force_multiplier.item())


def evaluate_forces(model, samples, batch_size, device, chunk_size):
    """Return per-component and per-atom force arrays (sigma, |error|)."""
    sig_c, err_c, sig_a, err_a, iter_a = [], [], [], [], []
    for batch in _iter_batches(samples, batch_size, device):
        forces, sigma = _predict_forces_sigma(model, batch, chunk_size)
        resid = forces - batch.forces
        sig_c.append(sigma.reshape(-1).cpu().numpy())
        err_c.append(resid.abs().reshape(-1).cpu().numpy())
        # Per-atom: RMS over x/y/z on both sides, so the two are commensurate.
        sig_a.append(model.per_atom_force_uncertainty(sigma).cpu().numpy())
        err_a.append(resid.pow(2).mean(dim=-1).sqrt().cpu().numpy())
        if hasattr(batch, "iteration"):
            iter_a.append(batch.iteration[batch.batch].cpu().numpy())
    return (
        np.concatenate(sig_c),
        np.concatenate(err_c),
        np.concatenate(sig_a),
        np.concatenate(err_a),
        np.concatenate(iter_a) if iter_a else None,
    )


def run_force_eval(model, samples, args, device, tag, common):
    """Evaluate force-uncertainty quality on one dataset."""
    print(f"[llpr-F] evaluating on {tag} ...")
    sig_c, err_c, sig_a, err_a, iters = evaluate_forces(
        model, samples, args.eval_batch_size, device, args.jacobian_chunk_size
    )
    # meV/A throughout.
    sig_c, err_c = sig_c * EV_TO_MEV, err_c * EV_TO_MEV
    sig_a, err_a = sig_a * EV_TO_MEV, err_a * EV_TO_MEV

    corr_comp = _correlations(sig_c, err_c)
    corr_atom = _correlations(sig_a, err_a)
    bin_sigma2, bin_mse, slope_mse, ratio = reliability(sig_a, err_a, args.n_bins)
    bin_err, bin_sigma, slope_sigma = error_binned_sigma(sig_a, err_a, args.n_bins)

    metrics = dict(common)
    metrics.update({
        "dataset": tag,
        "n_structures": len(samples),
        "n_atoms": int(sig_a.size),
        "correlations_per_component": corr_comp,
        "correlations_per_atom": corr_atom,
        "calibration": {
            "mse_over_sigma2_ratio": ratio,
            "slope_mse_vs_sigma2": slope_mse,
            "slope_sigma_vs_abserr": slope_sigma,
            "n_bins_used": int(len(bin_sigma2)),
        },
        "test_force_mae_meV_per_A": float(err_c.mean()),
        "test_force_rms_per_atom_meV_per_A": float(err_a.mean()),
    })
    if iters is not None:
        metrics["iteration_profile"] = iteration_profile(iters, sig_a, err_a)

    metrics_path = os.path.join(args.output_dir, f"llpr_force_metrics_{tag}.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"[llpr-F] wrote {metrics_path}")

    fig_path = os.path.join(args.output_dir, f"llpr_force_calibration_{tag}.png")
    make_figure(sig_a, err_a, corr_atom, bin_sigma2, bin_mse, ratio, fig_path,
                unit=r"meV/$\AA$", var_unit=r"meV$^2$/$\AA^2$")
    print(f"[llpr-F] wrote {fig_path}")

    arrays = dict(
        sigma_per_component=sig_c, abs_err_per_component=err_c,
        sigma_per_atom=sig_a, rms_err_per_atom=err_a,
        bin_sigma2=bin_sigma2, bin_mse=bin_mse,
        bin_err=bin_err, bin_sigma=bin_sigma,
    )
    if iters is not None:
        arrays["iteration"] = iters
    np.savez(os.path.join(args.output_dir, f"llpr_force_eval_arrays_{tag}.npz"),
             **arrays)
    return metrics


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Plain DimeNet++ baseline")
    p.add_argument("--train-db", required=True, help="Train LMDB (covariance + alpha)")
    p.add_argument("--test-db", required=True, help="Test LMDB (evaluation)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--target", default="both", choices=["energy", "forces", "both"],
                   help="Which LLPR branch to fit and evaluate")
    p.add_argument("--n-covariance-samples", type=int, default=10000)
    p.add_argument("--n-calibration-samples", type=int, default=10000,
                   help="Held-out train configs for alpha (disjoint from covariance)")
    p.add_argument("--extra-test-db", default=None,
                   help="Second test LMDB (e.g. full optimisation trajectories)")
    p.add_argument("--covariance-batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--calibration-method", default="squared_residuals",
                   choices=["squared_residuals", "absolute_residuals"])
    p.add_argument("--n-bins", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    # Force branch
    p.add_argument("--jacobian-chunk-size", type=int, default=0,
                   help="Feature components per backward pass when building the "
                        "feature Jacobian: 0 = all K at once (fastest), "
                        "1 = plain loop without vmap, >1 = chunked")
    p.add_argument("--force-energy-weight", type=float, default=0.0,
                   help="Weight of the energy covariance mixed into the force "
                        "Hessian (w_E/w_F of the training loss). 0 = force-only")
    p.add_argument("--energy-force-weight", type=float, default=0.0,
                   help="Weight of the force covariance mixed into the energy "
                        "Hessian (w_F/w_E). 0 = metatrain's energy-only Hessian")
    p.add_argument("--max-eval-samples", type=int, default=0,
                   help="Subsample the test sets to this many structures "
                        "(0 = all). The force branch costs K backward passes "
                        "per batch, so full trajectory sets get expensive")
    # Architecture (must match the baseline checkpoint; defaults mirror
    # configs/model/dimenetplusplus_llpr.yaml).
    p.add_argument("--node-latent-dim", type=int, default=50)
    p.add_argument("--hidden-channels", type=int, default=256)
    p.add_argument("--num-blocks", type=int, default=6)
    p.add_argument("--int-emb-size", type=int, default=64)
    p.add_argument("--basis-emb-size", type=int, default=8)
    p.add_argument("--out-emb-channels", type=int, default=256)
    p.add_argument("--num-spherical", type=int, default=7)
    p.add_argument("--num-radial", type=int, default=6)
    p.add_argument("--envelope-exponent", type=int, default=5)
    p.add_argument("--num-before-skip", type=int, default=1)
    p.add_argument("--num-after-skip", type=int, default=2)
    p.add_argument("--num-output-layers", type=int, default=3)
    p.add_argument("--cutoff", type=float, default=5.0)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    print(f"[llpr] device={device} target={args.target}")

    # --- Load data --------------------------------------------------------- #
    env = _open_lmdb(args.train_db)
    with env.begin() as txn:
        n_train = _db_length(txn, env)
    env.close()
    # Covariance and calibration sets are disjoint, as in metatrain (which
    # calibrates on a held-out validation split).
    n_cov = min(args.n_covariance_samples, n_train)
    n_cal = min(args.n_calibration_samples, n_train - n_cov)
    perm = rng.permutation(n_train) + 1  # 1-based
    cov_idx, cal_idx = perm[:n_cov], perm[n_cov : n_cov + n_cal]
    print(f"[llpr] reading cov={n_cov} cal={n_cal} train configs (of {n_train}) ...")
    cov_samples = read_lmdb(args.train_db, cov_idx)
    cal_samples = read_lmdb(args.train_db, cal_idx)
    print(f"[llpr] reading test set {args.test_db} ...")
    test_samples = read_lmdb(args.test_db, _eval_indices(args.test_db, args, rng))
    print(f"[llpr] cov={len(cov_samples)} cal={len(cal_samples)} "
          f"test={len(test_samples)}")

    if args.target in ("forces", "both"):
        for name, s in (("calibration", cal_samples), ("test", test_samples)):
            if not hasattr(s[0], "forces"):
                raise SystemExit(
                    f"[llpr] --target {args.target} needs reference forces, but the "
                    f"{name} set has none."
                )

    extra_samples = None
    if args.extra_test_db:
        print(f"[llpr] reading extra test set {args.extra_test_db} ...")
        extra_samples = read_lmdb(
            args.extra_test_db, _eval_indices(args.extra_test_db, args, rng)
        )
        print(f"[llpr] extra test={len(extra_samples)}")

    model = build_model(args, device)

    # --- Covariances -------------------------------------------------------- #
    # Both are accumulated before either is factorised, so that the mixing
    # options (--force-energy-weight / --energy-force-weight) can reach for the
    # other branch's covariance regardless of which branch runs first.
    need_energy_cov = args.target in ("energy", "both") or args.force_energy_weight != 0.0
    need_force_cov = args.target in ("forces", "both") or args.energy_force_weight != 0.0
    if need_energy_cov:
        print("[llpr] accumulating energy covariance ...")
        fit_covariance(model, cov_samples, args.covariance_batch_size, device)
    if need_force_cov:
        print("[llpr-F] accumulating force covariance ...")
        fit_force_covariance(model, cov_samples, args.covariance_batch_size,
                             device, args.jacobian_chunk_size)

    # --- Energy branch ------------------------------------------------------ #
    if args.target in ("energy", "both"):
        model.compute_cholesky(force_weight=args.energy_force_weight)
        print(f"[llpr] regularizer r = {model.ll_regularizer.item():.1e}")
        print("[llpr] calibrating alpha on held-out split ...")
        alpha = calibrate_alpha(model, cal_samples, args.covariance_batch_size,
                                device, args.calibration_method)
        print(f"[llpr] alpha = {alpha:.6g}")

        common = {
            "calibration_method": args.calibration_method,
            "alpha_multiplier": alpha,
            "regularizer": float(model.ll_regularizer.item()),
            "energy_force_weight": args.energy_force_weight,
            "covariance_spectrum": covariance_spectrum(model.ll_covariance),
            "n_covariance": len(cov_samples),
            "n_calibration": len(cal_samples),
            "units": "meV/atom",
        }
        run_eval(model, test_samples, args, device, "test", common)
        if extra_samples is not None:
            run_eval(model, extra_samples, args, device, "trajectories", common)

    # --- Force branch ------------------------------------------------------- #
    if args.target in ("forces", "both"):
        model.compute_force_cholesky(energy_weight=args.force_energy_weight)
        print(f"[llpr-F] regularizer r = {model.ll_force_regularizer.item():.1e}")
        print("[llpr-F] calibrating alpha_F on held-out split ...")
        alpha_f = calibrate_alpha_forces(model, cal_samples,
                                         args.covariance_batch_size, device,
                                         args.calibration_method,
                                         args.jacobian_chunk_size)
        print(f"[llpr-F] alpha_F = {alpha_f:.6g}")

        common_f = {
            "calibration_method": args.calibration_method,
            "alpha_force_multiplier": alpha_f,
            "force_regularizer": float(model.ll_force_regularizer.item()),
            "force_energy_weight": args.force_energy_weight,
            "force_covariance_spectrum": covariance_spectrum(model.ll_force_covariance),
            "n_covariance": len(cov_samples),
            "n_calibration": len(cal_samples),
            "units": "meV/A",
        }
        run_force_eval(model, test_samples, args, device, "test", common_f)
        if extra_samples is not None:
            run_force_eval(model, extra_samples, args, device, "trajectories",
                           common_f)

    ckpt_path = os.path.join(args.output_dir, "llpr_calibrated_nnp")
    torch.save(model.state_dict(), ckpt_path)
    print(f"[llpr] wrote calibrated checkpoint {ckpt_path}")


if __name__ == "__main__":
    main()
