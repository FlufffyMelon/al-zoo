#!/usr/bin/env python3
"""Scatter final success_pct vs the compute spent to reach it.

Companion to autoresearch/plot_success_vs_time.py, but for the data-composition /
data-quantity rounds (exp11-30). Each experiment is one dot at (compute, success_pct),
coloured by which axis it probes so the compute/quality trade-off is legible:

  quantity     - 1:1 mix, growing base = genuinely NEW confs from the 500k LMDB
  composition  - total FIXED at 40k, only the replay:base mix changes (near-constant compute)
  stack        - replay-heavy mix at higher total = buffer OVER-SAMPLED (no new info)

The x-axis is selectable. train_steps is the exact, hardware-independent compute
(= gradient steps, proportional to total_samples x 200 epochs). finetune_h is the
real GPU wall-time but is noisy across nodes.

Usage:
    python plot_success_vs_compute.py                       # ./success_vs_compute.tsv -> ./success_vs_compute.png
    python plot_success_vs_compute.py --x finetune_h        # real GPU-hours on x
    python plot_success_vs_compute.py --x train_steps       # exact compute (default)
    python plot_success_vs_compute.py --x total_samples --logx
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GROUP_STYLE = {
    "quantity":    ("#2980b9", "o", "quantity (new base data, 1:1)"),
    "composition": ("#27ae60", "s", "composition (fixed 40k, mix sweep)"),
    "stack":       ("#c0392b", "^", "stack (buffer over-sampled)"),
}
XLABEL = {
    "train_steps":   "training steps (exact compute, prop. to samples x epochs)",
    "finetune_h":    "finetune wall-time (GPU-hours, node-noisy)",
    "total_samples": "total samples / epoch",
}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=os.path.join(here, "success_vs_compute.tsv"))
    ap.add_argument("--out", default=os.path.join(here, "success_vs_compute.png"))
    ap.add_argument("--x", default="train_steps",
                    choices=["train_steps", "finetune_h", "total_samples"])
    ap.add_argument("--logx", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.tsv, sep="\t")
    for col in ("success_pct", "train_steps", "finetune_h", "total_samples"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["success_pct"].notna() & df[args.x].notna()].reset_index(drop=True)

    x = df[args.x].to_numpy(dtype=float)
    y = df["success_pct"].to_numpy(dtype=float)
    r = np.corrcoef(x, y)[0, 1]

    fig, ax = plt.subplots(figsize=(12, 8))

    for grp, (colour, marker, label) in GROUP_STYLE.items():
        sub = df[df["group"] == grp]
        ax.scatter(sub[args.x], sub["success_pct"], c=colour, marker=marker, s=90,
                   zorder=3, edgecolors="black", linewidths=0.5, label=label)

    # Champion + the compute-matched loser it beats: same ~compute, new data wins.
    champ = df[df["exp_id"] == "exp19"]
    stack = df[df["exp_id"] == "exp30"]
    if not champ.empty and not stack.empty:
        ax.annotate("", xy=(champ[args.x].iloc[0], champ["success_pct"].iloc[0]),
                    xytext=(stack[args.x].iloc[0], stack["success_pct"].iloc[0]),
                    arrowprops=dict(arrowstyle="->", color="#7f8c8d", ls="--", lw=1.5))
        ax.text(champ[args.x].iloc[0], (champ["success_pct"].iloc[0] + stack["success_pct"].iloc[0]) / 2,
                "  same compute:\n  new data +0.75pp", fontsize=8, color="#7f8c8d", va="center")

    # Global least-squares trend + Pearson (matches the sibling script's read).
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, slope * xs + intercept, color="#e67e22", lw=2, alpha=0.7, zorder=1,
            label=f"global fit (Pearson r = {r:.2f})")

    ax.axhline(93.28, color="#8e44ad", lw=1, ls=":", alpha=0.6, zorder=0)
    ax.text(x.min(), 93.30, "champion base100k = 93.28", fontsize=8, color="#8e44ad", va="bottom")

    for _, row in df.iterrows():
        ax.annotate(str(row["exp_id"]).replace("exp", ""),
                    (row[args.x], row["success_pct"]),
                    textcoords="offset points", xytext=(5, 4),
                    fontsize=7, color="#555555")

    if args.logx:
        ax.set_xscale("log")
    ax.set_xlabel(XLABEL[args.x], fontsize=12)
    ax.set_ylabel("final success_pct (higher is better)", fontsize=12)
    ax.set_title("Final metric vs compute spent  -  more compute only pays as NEW data", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved {args.out}  (x={args.x}, Pearson r={r:.3f}, slope={slope:.3e} pp/unit)")


if __name__ == "__main__":
    main()
