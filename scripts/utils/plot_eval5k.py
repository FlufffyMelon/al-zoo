"""Plot the AL curves for the prod5k DFT evals (0/1000/.../5000 conformations).

Both metrics are averaged over the conformations whose DFT call came back, and
are recomputed from the per-conformation evaluation_metrics.txt rather than read
from summary_metrics.json. Two reasons:

  * a failed DFT call says nothing about the model, so counting it as 0% mixes
    worker flakiness into a model-quality metric -- and the failure rate does
    vary a lot between runs (7 to 73 conformations out of 2000);
  * `success_pct` in summary_metrics.json is not comparable across these runs.
    GOLF/pipelines.py now divides by len(metrics), but the MVE/DE/OpenFF
    summaries were produced by an earlier revision that divided by the number of
    conformations with a DFT answer, so the stored fields use two different
    denominators.

`pct_of_minimized_energy` is null exactly when the DFT call failed, which is
what identifies the conformations to drop.

Usage:
    python plot_eval5k.py [--results-root DIR] [--out-dir DIR]
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFS = [0, 1000, 2000, 3000, 4000, 5000]

# label, results subdir, colour, marker
METHODS = [
    ("MVE", "mve_eval5k", "#1f77b4", "o"),
    ("DE", "de_eval5k", "#d62728", "s"),
    ("OpenFF", "openff_eval5k", "#2ca02c", "^"),
    ("LLPR (energy)", "llpr_eval5k", "#9467bd", "D"),
    ("LLPR (forces)", "llpr_force_eval5k", "#ff7f0e", "v"),
    ("Ensemble of heads", "ensemble_heads_eval5k", "#8c564b", "P"),
    ("MVE dual (energy)", "mve_dual_energy_eval5k", "#17becf", "X"),
    ("MVE dual (forces)", "mve_dual_force_eval5k", "#e377c2", "*"),
]


def series(results_root, subdir):
    success, energy, dropped = [], [], []
    for conf in CONFS:
        path = os.path.join(results_root, subdir, f"conf_{conf}", "evaluation_metrics.txt")
        with open(path, encoding="utf-8") as fh:
            records = [json.loads(line) for line in fh if line.strip()]
        valid = [r for r in records if r["pct_of_minimized_energy"] is not None]
        n = len(valid)
        success.append(sum(r["success"] for r in valid) / n * 100)
        energy.append(sum(r["pct_of_minimized_energy"] for r in valid) / n * 100)
        dropped.append(len(records) - n)
    return success, energy, dropped


def plot(data, key, title, ylabel, ylim, out_path):
    fig, ax = plt.subplots(figsize=(12, 6.67), dpi=120)
    for label, colour, marker in [(m[0], m[2], m[3]) for m in METHODS]:
        if label not in data:
            continue
        ax.plot(CONFS, data[label][key], color=colour, marker=marker,
                markersize=8, linewidth=2, label=label)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Conformations in replay buffer (collected via active learning)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(CONFS)
    ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    # Outside the axes: with eight methods an inset legend always covers a curve.
    ax.legend(title="Acquisition", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    data = {}
    for label, subdir, _, _ in METHODS:
        try:
            success, energy, dropped = series(args.results_root, subdir)
        except FileNotFoundError as exc:
            print(f"skipping {label}: {exc}")
            continue
        data[label] = {"success": success, "energy": energy}
        print(f"{label:7} success={[round(v, 2) for v in success]}")
        print(f"{label:7} energy ={[round(v, 3) for v in energy]}")
        print(f"{label:7} dropped(no DFT answer)={dropped}")

    plot(data, "success",
         "Optimization success rate vs. replay-buffer size",
         "pct_of_success (%)  [over confs with a DFT answer]",
         (66, 95),
         os.path.join(args.out_dir, "eval5k_pct_of_success.png"))

    # DE at conf=0 sits far below both windows (18.8% success, 87.4% energy) and
    # is left clipped; fitting it in would flatten the region where the four
    # methods actually separate.
    plot(data, "energy",
         "Percent of minimized energy vs. replay-buffer size",
         "pct_of_minimized_energy (%)  [over confs with a DFT answer]",
         (98.2, 100.6),
         os.path.join(args.out_dir, "eval5k_pct_of_minimized_energy.png"))


if __name__ == "__main__":
    main()
