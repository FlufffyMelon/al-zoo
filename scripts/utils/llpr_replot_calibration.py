"""Publication-style calibration figure from a saved llpr_*_eval_arrays_*.npz.

Two panels, following the reference layout used for the energy LLPR figures:
  left  — per-atom |error| vs sigma, log-log, with y=x and x2 / x5 / x10 bands
  right — binned MSE vs binned sigma^2, log-log, with y=x

The scatter is subsampled for legibility, but every correlation coefficient is
computed on the full array. A third figure with the optimisation-step profile is
written when the npz carries an `iteration` array.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#4878b0"


def _rankdata(x):
    order = np.argsort(x, kind="stable")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = np.arange(1, x.size + 1, dtype=np.float64)
    xs = x[order]
    start = 0
    for i in range(1, xs.size + 1):
        if i == xs.size or xs[i] != xs[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i
    return ranks


def _spearman(a, b):
    return float(np.corrcoef(_rankdata(a), _rankdata(b))[0, 1])


def _style(ax):
    ax.grid(True, which="major", ls="-", lw=0.6, color="0.88")
    ax.grid(True, which="minor", ls="-", lw=0.4, color="0.94")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=14)
    for s in ax.spines.values():
        s.set_linewidth(1.2)


def _limits(x, lo_q=0.2, hi_q=99.9, pad=1.25):
    lo = np.percentile(x, lo_q)
    hi = np.percentile(x, hi_q)
    return lo / pad, hi * pad


def calibration_figure(sigma, err, bin_sigma2, bin_mse, ratio, out_path,
                       unit, var_unit, max_points, seed=0):
    keep = np.isfinite(sigma) & np.isfinite(err) & (sigma > 0) & (err > 0)
    sigma, err = sigma[keep], err[keep]

    corr = {
        "pearson": float(np.corrcoef(sigma, err)[0, 1]),
        "spearman": _spearman(sigma, err),
    }

    if sigma.size > max_points:
        idx = np.random.default_rng(seed).choice(sigma.size, max_points,
                                                 replace=False)
        s_plot, e_plot = sigma[idx], err[idx]
    else:
        s_plot, e_plot = sigma, err

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.5, 6.4))

    axL.scatter(s_plot, e_plot, s=26, alpha=0.5, color=BLUE, edgecolors="none")
    xlo, xhi = _limits(sigma)
    ylo, yhi = _limits(err)
    line = np.array([min(xlo, ylo) * 0.1, max(xhi, yhi) * 10])
    axL.plot(line, line, "k-", lw=2.4, label="y = x", zorder=4)
    for factor, style in [(2, "-"), (5, "--"), (10, ":")]:
        axL.plot(line, line * factor, color="0.35", ls=style, lw=1.1, zorder=3)
        axL.plot(line, line / factor, color="0.35", ls=style, lw=1.1, zorder=3)
    axL.set_xscale("log")
    axL.set_yscale("log")
    axL.set_xlim(xlo, xhi)
    axL.set_ylim(ylo, yhi)
    axL.set_xlabel(rf"Estimated error $\sigma$ ({unit})", fontsize=17)
    axL.set_ylabel(f"Absolute error ({unit})", fontsize=17)
    axL.legend(loc="upper left", fontsize=15)
    axL.text(0.97, 0.03,
             f"Spearman = {corr['spearman']:.3f}\nPearson = {corr['pearson']:.3f}",
             transform=axL.transAxes, ha="right", va="bottom", fontsize=15,
             bbox=dict(boxstyle="round", fc="white", ec="0.6"))
    _style(axL)

    axR.scatter(bin_sigma2, bin_mse, s=110, color=BLUE, edgecolors="none",
                zorder=3)
    lo2 = min(bin_sigma2.min(), bin_mse.min()) / 1.4
    hi2 = max(bin_sigma2.max(), bin_mse.max()) * 1.4
    axR.plot([lo2, hi2], [lo2, hi2], "k-", lw=2.4, label="y = x")
    axR.set_xscale("log")
    axR.set_yscale("log")
    axR.set_xlim(lo2, hi2)
    axR.set_ylim(lo2, hi2)
    axR.set_xlabel(rf"Estimated variance $\sigma^2$ ({var_unit})", fontsize=17)
    axR.set_ylabel(f"Mean squared error ({var_unit})", fontsize=17)
    axR.legend(loc="upper left", fontsize=15)
    axR.text(0.97, 0.03,
             r"$\langle$MSE$\rangle/\langle\sigma^2\rangle$ = " f"{ratio:.2f}",
             transform=axR.transAxes, ha="right", va="bottom", fontsize=15,
             bbox=dict(boxstyle="round", fc="white", ec="0.6"))
    _style(axR)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return corr


def iteration_figure(iters, sigma, err, out_path, unit, n_bins=20):
    keep = np.isfinite(sigma) & np.isfinite(err)
    iters, sigma, err = iters[keep], sigma[keep], err[keep]

    edges = np.unique(np.quantile(iters, np.linspace(0, 1, n_bins + 1)))
    idx = np.digitize(iters, edges[1:-1])
    it, sm, sq1, sq3, em = [], [], [], [], []
    for b in range(idx.max() + 1):
        m = idx == b
        if m.sum() < 8:
            continue
        it.append(iters[m].mean())
        sm.append(np.median(sigma[m]))
        sq1.append(np.percentile(sigma[m], 25))
        sq3.append(np.percentile(sigma[m], 75))
        em.append(np.median(err[m]))
    it = np.array(it)

    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    ax.fill_between(it, sq1, sq3, color=BLUE, alpha=0.20,
                    label=r"$\sigma$ interquartile range")
    ax.plot(it, sm, "-o", color=BLUE, lw=2.2, ms=7,
            label=r"median $\sigma$")
    ax.plot(it, em, "-s", color="#c44e52", lw=2.2, ms=6,
            label="median |error|")
    ax.set_xscale("log")
    ax.set_xlabel("Optimisation step", fontsize=17)
    ax.set_ylabel(f"Per-atom magnitude ({unit})", fontsize=17)
    ax.legend(fontsize=14, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return {"iter_mean": it.tolist(), "sigma_median": sm,
            "abs_err_median": em}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True)
    p.add_argument("--metrics", default=None,
                   help="matching llpr_*_metrics_*.json, for the MSE/sigma^2 ratio")
    p.add_argument("--branch", default="forces", choices=["forces", "energy"])
    p.add_argument("--out-prefix", required=True)
    p.add_argument("--max-points", type=int, default=4000)
    p.add_argument("--label", default="")
    args = p.parse_args()

    d = np.load(args.npz)
    if args.branch == "forces":
        sigma = d["sigma_per_atom"].astype(np.float64)
        err = d["rms_err_per_atom"].astype(np.float64)
        unit = r"meV/$\mathrm{\AA}$"
        var_unit = r"meV$^2$/$\mathrm{\AA}^2$"
    else:
        sigma = d["sigma_per_atom"].astype(np.float64)
        err = d["abs_err_per_atom"].astype(np.float64)
        unit = "meV/atom"
        var_unit = r"meV$^2$/atom$^2$"

    ratio = float(np.mean(err ** 2) / np.mean(sigma ** 2))
    if args.metrics and os.path.exists(args.metrics):
        m = json.load(open(args.metrics))
        ratio = m.get("calibration", {}).get("mse_over_sigma2_ratio", ratio)

    calib_png = f"{args.out_prefix}_calibration.png"
    corr = calibration_figure(sigma, err, d["bin_sigma2"].astype(np.float64),
                              d["bin_mse"].astype(np.float64), ratio, calib_png,
                              unit, var_unit, args.max_points)
    print(f"[replot] {args.label} wrote {calib_png}")
    print(f"[replot] {args.label} n={sigma.size} spearman={corr['spearman']:.3f} "
          f"pearson={corr['pearson']:.3f} ratio={ratio:.2f}")

    if "iteration" in d.files:
        iter_png = f"{args.out_prefix}_iteration.png"
        prof = iteration_figure(d["iteration"].astype(np.float64), sigma, err,
                                iter_png, unit)
        print(f"[replot] {args.label} wrote {iter_png}")
        first, last = prof["sigma_median"][0], prof["sigma_median"][-1]
        print(f"[replot] {args.label} sigma median {first:.3f} -> {last:.3f} "
              f"({last / first:.2f}x over the trajectory)")


if __name__ == "__main__":
    main()
