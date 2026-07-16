#!/usr/bin/env python3
"""Plot autoresearch_code progress from experiments.tsv (à la karpathy/autoresearch progress.png).

Our primary metric is success_pct (HIGHER is better), so this is the mirror of
karpathy's val_bpb plot: a running *maximum* over the experiments, with the
in-sim control and the strong-data control drawn as reference lines.

This is the autoresearch_code twin of ../autoresearch/plot_progress.py, adapted to
this harness's wider schema (id / hypothesis / decision) and its two data regimes
(round-1 weak-data ~88 vs round-2/3 strong-data ~92).

Usage:
    python plot_progress.py                        # reads ./experiments.tsv -> ./progress.png
    python plot_progress.py --tsv experiments.tsv --out progress.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

# 1-sigma binomial eval noise floor at p~0.9, n=2000 (~0.73pp). Used only for a
# faint band around the running best so "within-noise" clusters are visible.
NOISE_PP = 0.73


def read_experiments(tsv_path):
    """Read the TSV, dropping the ``#``-prefixed commentary rows."""
    rows = []
    with open(tsv_path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            rows.append(line.rstrip("\n").split("\t"))
    # Pad/truncate ragged rows to the header width so pandas is happy.
    width = len(header)
    rows = [(r + [""] * width)[:width] for r in rows]
    return pd.DataFrame(rows, columns=header)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", default=os.path.join(here, "experiments.tsv"))
    ap.add_argument("--out", default=os.path.join(here, "progress.png"))
    args = ap.parse_args()

    df = read_experiments(args.tsv)
    df["success_pct"] = pd.to_numeric(df["success_pct"], errors="coerce")
    df["decision"] = df["decision"].astype(str).str.strip().str.lower()

    # Reference lines from the control rows.
    def decision_val(decision):
        rows = df[df["decision"] == decision]
        rows = rows[rows["success_pct"].notna()]
        return rows["success_pct"].iloc[0] if len(rows) else None

    control = decision_val("ref")        # exp00, unmodified in-sim control
    anchor = decision_val("anchor")      # exp11, strong-data in-harness control

    # Actual experiments = exp* rows with a measured success_pct.
    exp = df[df["id"].astype(str).str.startswith("exp")].copy()
    exp = exp[exp["success_pct"].notna()].reset_index(drop=True)

    # Drop catastrophically-broken runs (training blew up, not a lever result) so
    # they don't crush the y-axis; mirror of the original's status != CRASH filter.
    if control is not None:
        crashed = exp[exp["success_pct"] < control - 20]
        exp = exp[exp["success_pct"] >= control - 20].reset_index(drop=True)
        n_crashed = len(crashed)
    else:
        n_crashed = 0

    exp["x"] = range(1, len(exp) + 1)

    fig, ax = plt.subplots(figsize=(16, 8))

    # Reference lines.
    if control is not None:
        ax.axhline(control, color="#888888", ls="--", lw=1.5, zorder=1)
        ax.annotate(f"in-sim control ({control:.2f})",
                    (exp["x"].iloc[0], control), textcoords="offset points",
                    xytext=(0, -14), fontsize=9, color="#666666")
    if anchor is not None:
        ax.axhline(anchor, color="#e67e22", ls="--", lw=1.5, zorder=1)
        ax.annotate(f"strong-data control ({anchor:.2f})",
                    (exp["x"].iloc[0], anchor), textcoords="offset points",
                    xytext=(0, 4), fontsize=9, color="#e67e22")

    # A point is a "new best" only if it strictly exceeds every prior result.
    cummax = exp["success_pct"].cummax()
    improved = exp["success_pct"] > cummax.shift(1).fillna(float("-inf"))

    # Faint noise band around the running best (+/- 1 sigma): points inside it are
    # statistically indistinguishable from the current best.
    ax.fill_between(exp["x"], cummax - NOISE_PP, cummax + NOISE_PP, step="post",
                    color="#27ae60", alpha=0.08, zorder=1,
                    label=f"+/-1sigma noise ({NOISE_PP:.2f}pp)")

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
        desc = str(row["hypothesis"]).strip()
        if len(desc) > 42:
            desc = desc[:39] + "..."
        ax.annotate(f"{desc}", (row["x"], row["success_pct"]),
                    textcoords="offset points", xytext=(6, -6), fontsize=8,
                    color="#1a7a3a", alpha=0.9, rotation=-60, ha="left", va="top")

    n_kept = int(improved.sum())
    title = (f"autoresearch_code Progress: {len(exp)} experiments, "
             f"{n_kept} kept improvements")
    if n_crashed:
        title += f" ({n_crashed} crashed run(s) hidden)"
    ax.set_xlabel("Experiment #", fontsize=12)
    ax.set_ylabel("success_pct (higher is better)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(exp["x"])
    ax.set_xticklabels(exp["id"], rotation=45, ha="right", fontsize=8)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.2)

    # Y range: span the interesting region (control up to a bit past the best).
    lo_candidates = [v for v in (control, exp["success_pct"].min()) if v is not None]
    hi_candidates = [v for v in (anchor, exp["success_pct"].max()) if v is not None]
    lo, hi = min(lo_candidates), max(hi_candidates)
    margin = (hi - lo) * 0.12 or 1.0
    ax.set_ylim(lo - margin, hi + margin)

    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
