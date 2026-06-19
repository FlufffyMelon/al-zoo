#!/usr/bin/env python3
"""Scatter success_pct vs finetune wall-time to eyeball the speed/quality trade-off.

Companion to plot_progress.py. Each kept/discarded experiment is one dot at
(finetune_h, success_pct); we draw a least-squares trend line and print the
Pearson correlation so it's obvious whether "more compute -> higher success".

Usage:
    python plot_success_vs_time.py                 # ./results.tsv -> ./success_vs_time.png
    python plot_success_vs_time.py --tsv results.tsv --out success_vs_time.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=os.path.join(here, "results.tsv"))
    ap.add_argument("--out", default=os.path.join(here, "success_vs_time.png"))
    args = ap.parse_args()

    df = pd.read_csv(args.tsv, sep="\t")
    df["success_pct"] = pd.to_numeric(df["success_pct"], errors="coerce")
    df["finetune_h"] = pd.to_numeric(df["finetune_h"], errors="coerce")
    df["status"] = df["status"].astype(str).str.strip().str.upper()

    exp = df[df["exp_id"].astype(str).str.startswith("exp")].copy()
    exp = exp[exp["success_pct"].notna() & exp["finetune_h"].notna()]
    exp = exp.reset_index(drop=True)

    x = exp["finetune_h"].to_numpy()
    y = exp["success_pct"].to_numpy()
    r = np.corrcoef(x, y)[0, 1]

    fig, ax = plt.subplots(figsize=(12, 8))

    # Colour kept vs discarded so the trend isn't read as "just pick the slowest".
    kept = exp["status"] == "KEEP"
    ax.scatter(x[kept], y[kept], c="#2ecc71", s=60, zorder=3,
               edgecolors="black", linewidths=0.5, label="keep")
    ax.scatter(x[~kept], y[~kept], c="#cccccc", s=45, zorder=2,
               edgecolors="black", linewidths=0.3, label="discard")

    # Least-squares trend line.
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, slope * xs + intercept, color="#e67e22", lw=2, alpha=0.8,
            zorder=1, label=f"fit: {slope:+.2f} pp/h")

    # Label each point with its exp id.
    for _, row in exp.iterrows():
        ax.annotate(str(row["exp_id"]).replace("exp", ""),
                    (row["finetune_h"], row["success_pct"]),
                    textcoords="offset points", xytext=(5, 3),
                    fontsize=7, color="#555555")

    ax.set_xlabel("finetune_h (FPS-based compute hours)", fontsize=12)
    ax.set_ylabel("success_pct (higher is better)", fontsize=12)
    ax.set_title(f"Success vs compute time  -  Pearson r = {r:.2f}", fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved to {args.out}  (Pearson r = {r:.3f}, slope = {slope:.3f} pp/h)")


if __name__ == "__main__":
    main()
