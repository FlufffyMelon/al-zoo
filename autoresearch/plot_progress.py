#!/usr/bin/env python3
"""Plot autoresearch progress from results.tsv (à la karpathy/autoresearch progress.png).

Our primary metric is success_pct (HIGHER is better), so this is the mirror of
karpathy's val_bpb plot: running *maximum* over kept experiments, with the
pre-training baseline and the real active-learning target drawn as reference
lines.

Usage:
    python plot_progress.py                 # reads ./results.tsv -> ./progress.png
    python plot_progress.py --tsv results.tsv --out progress.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=os.path.join(here, "results.tsv"))
    ap.add_argument("--out", default=os.path.join(here, "progress.png"))
    args = ap.parse_args()

    df = pd.read_csv(args.tsv, sep="\t")
    df["success_pct"] = pd.to_numeric(df["success_pct"], errors="coerce")
    df["divergence_pct"] = pd.to_numeric(df["divergence_pct"], errors="coerce")
    df["status"] = df["status"].astype(str).str.strip().str.upper()

    # Reference lines from the context rows.
    def status_val(status):
        rows = df[df["status"] == status]
        return rows["success_pct"].iloc[0] if len(rows) else None

    baseline = status_val("BASELINE")        # pre-training (epoch 500) model
    target = status_val("REFERENCE")         # user's real active-learning run

    # Actual experiments = exp* rows that have a measured success_pct.
    exp = df[df["exp_id"].astype(str).str.startswith("exp")].copy()
    exp = exp[exp["success_pct"].notna() & (exp["status"] != "CRASH")]
    exp = exp.reset_index(drop=True)
    exp["x"] = range(1, len(exp) + 1)

    fig, ax = plt.subplots(figsize=(16, 8))

    # Reference lines.
    if baseline is not None:
        ax.axhline(baseline, color="#888888", ls="--", lw=1.5, zorder=1)
        ax.annotate(f"pre-train baseline ({baseline:.2f})",
                    (exp["x"].iloc[0], baseline), textcoords="offset points",
                    xytext=(0, -14), fontsize=9, color="#666666")
    if target is not None:
        ax.axhline(target, color="#e67e22", ls="--", lw=1.5, zorder=1)
        ax.annotate(f"real-AL target ({target:.2f})",
                    (exp["x"].iloc[0], target), textcoords="offset points",
                    xytext=(0, 4), fontsize=9, color="#e67e22")

    # A point is a "new best" only if it strictly exceeds every prior result.
    cummax = exp["success_pct"].cummax()
    improved = exp["success_pct"] > cummax.shift(1).fillna(float("-inf"))

    # Points under the progress curve: faint grey dots.
    other = exp[~improved]
    ax.scatter(other["x"], other["success_pct"], c="#cccccc", s=18, alpha=0.6,
               zorder=2, label="Other")

    # New-best experiments: prominent green dots.
    best = exp[improved]
    ax.scatter(best["x"], best["success_pct"], c="#2ecc71", s=55, zorder=4,
               label="New best", edgecolors="black", linewidths=0.5)

    # Running best (max) staircase over all experiments.
    ax.step(exp["x"], cummax, where="post", color="#27ae60",
            lw=2, alpha=0.7, zorder=3, label="Running best")

    # Label only the new-best points; text reads toward the bottom-right.
    for _, row in best.iterrows():
        desc = str(row["description"]).strip()
        if len(desc) > 42:
            desc = desc[:39] + "..."
        ax.annotate(f"{desc}", (row["x"], row["success_pct"]),
                    textcoords="offset points", xytext=(6, -6), fontsize=8,
                    color="#1a7a3a", alpha=0.9, rotation=-60, ha="left", va="top")

    n_kept = int(improved.sum())
    ax.set_xlabel("Experiment #", fontsize=12)
    ax.set_ylabel("success_pct (higher is better)", fontsize=12)
    ax.set_title(f"Autoresearch Progress: {len(exp)} experiments, "
                 f"{n_kept} kept improvements", fontsize=14)
    ax.set_xticks(exp["x"])
    ax.set_xticklabels(exp["exp_id"], rotation=45, ha="right", fontsize=8)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.2)

    # Y range: span the interesting region (baseline up to a bit past the best).
    lo_candidates = [v for v in (baseline, exp["success_pct"].min()) if v is not None]
    hi_candidates = [v for v in (target, exp["success_pct"].max()) if v is not None]
    lo, hi = min(lo_candidates), max(hi_candidates)
    margin = (hi - lo) * 0.12 or 1.0
    ax.set_ylim(lo - margin, hi + margin)

    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
