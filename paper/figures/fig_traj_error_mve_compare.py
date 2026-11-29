"""Plot the pretrained, AL and RS checkpoints of MVE on fixed DFT trajectories (Fig. 5 of the main text).

Input: paper/derived/traj_profiles_v5.csv (paper/derive_traj_profiles_v5.py), the FIVE normalized-step
intervals of the v5 rule (centres t/(L-1) = 0.1, 0.3, 0.5, 0.7, 0.9): the DFT trajectory of conformation 1145
is excluded from D_traj, 1999 trajectories remain; a conformation carries the weight 1/m per frame, m
recounted on the merged intervals. Panel (a): the weighted median of the force error, each frame inheriting
the weight 1/m of its conformation (the robust analogue of the MAE; the finest available quantity is the
per-frame mean |dF| over the 3N force components -- the per-component values are not stored, see
paper/derive_traj_profiles_v5.py). Panel (b): the weighted median of the cosine similarity.
Points are the interval medians; lines are smoothing cubic splines (scipy UnivariateSpline, not
interpolating: s = n * sigma^2 with sigma ~ the sampling noise of a median, ~2.5 % of the vertical span of
the panel), fitted directly on the interval centres -- the curves are not saturating, so no log transform
is needed. The styles and figure dimensions follow fig3b_mae_start_final.py.
"""

import argparse
import csv
from math import isfinite
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
from scipy.interpolate import UnivariateSpline

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT.parent / "AL_for_optim_bench" / "figures"
FIGURE_NAME = "fig_traj_error_mve_compare"
SCALE = 1.44
FIGSIZE = (8 * SCALE, 2.5 * SCALE)
DPI = 300
LABEL_FS = 14
TICK_FS = 12
LEGEND_FS = 12
LINE_WIDTH = 2.5
MARKER_SIZE = 6.8
MARKER_EDGE_WIDTH = 1.2
GRID_ALPHA = 0.5
PAD = 0.08

# AIRI palette and MVE square marker from Fig. 3b. RS uses open markers as in Fig. 4.
SERIES = {
    "mve_N0": ("Pretrained MVE", "#909393", "#4A4A4A", "#161C27", "-"),
    "mve_N5000": ("After active learning", "#2FBEAD", "#188C87", "#005A60", "-"),
    "random_mve_N5000": ("After random sampling", "#188C87", "white", "#005A60", "--"),
}


def read_profiles(path):
    """v5 profiles of paper/derived/traj_profiles_v5.csv: the trajectory of conformation 1145 is excluded."""
    profiles = {checkpoint: [] for checkpoint in SERIES}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["checkpoint"] in profiles:
                profiles[row["checkpoint"]].append(row)

    expected_bins = list(range(1, 6))
    for checkpoint, rows in profiles.items():
        rows.sort(key=lambda row: int(row["bin"]))
        if [int(row["bin"]) for row in rows] != expected_bins:
            raise ValueError(f"Expected five normalized-step intervals for {checkpoint}")
    return profiles


def plot(profiles, output_dir):
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=FIGSIZE, dpi=DPI)
    panels = (
        ("F_med_HaA", 1e3, r"MedAE$_F$ ($10^{-3}$ Hartree/Å)", (0.3, 0.4, 0.5, 0.6, 0.7), 0.010),
        ("F_cos_median", 1, "cos", (0, 0.25, 0.5, 0.75, 1), 0.025),
    )
    for axis, (column, scale, ylabel, ticks, sigma), tag in zip(axes, panels, "ab"):
        axis.grid(alpha=GRID_ALPHA)
        print(f"--- {ylabel} ---")
        for checkpoint, (label, color, face, edge, linestyle) in SERIES.items():
            rows = profiles[checkpoint]
            x = np.array([(float(row["bin_lo"]) + float(row["bin_hi"])) / 2 for row in rows])
            y = np.array([scale * float(row[column]) for row in rows])
            if not all(isfinite(value) for value in y):
                raise ValueError(f"Non-finite {column} values for {checkpoint}")
            spl = UnivariateSpline(x, y, k=3, s=len(x) * sigma ** 2)
            grid = np.linspace(x.min(), x.max(), 300)
            axis.plot(
                grid, spl(grid), color=color, linestyle=linestyle, linewidth=LINE_WIDTH, zorder=2,
            )
            axis.plot(
                x, y, linestyle="none", label=label, marker="s", markersize=MARKER_SIZE,
                markerfacecolor=face, markeredgecolor=edge, markeredgewidth=MARKER_EDGE_WIDTH, zorder=3,
            )
            print(f"{label:26s}", " ".join(f"{value:5.2f}" for value in y))
        axis.set_xlabel(r"Normalized step, $t/(L-1)$", fontsize=LABEL_FS)
        axis.set_ylabel(ylabel, fontsize=LABEL_FS)
        axis.set_xticks((0, 0.2, 0.4, 0.6, 0.8, 1))
        axis.set_yticks(ticks, labels=[f"{tick:g}" for tick in ticks])
        axis.minorticks_off()
        axis.tick_params(labelsize=TICK_FS)
        axis.text(-0.02, 1.03, f"({tag})", transform=axis.transAxes,
                  fontsize=LABEL_FS, ha="right", va="bottom")

    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=LEGEND_FS,
               loc="lower center", ncol=len(SERIES), bbox_to_anchor=(0.5, 1.0))

    for axis in axes:
        box = axis.get_position()
        width, height = box.width * FIGSIZE[0], box.height * FIGSIZE[1]
        margin = PAD * min(width, height)
        x_pad = margin / (width - 2 * margin)
        axis.set_xlim(-x_pad, 1 + x_pad)

        first_tick, last_tick = axis.get_yticks()[[0, -1]]
        values = [value for line in axis.lines for value in line.get_ydata()]
        lower, upper = min(first_tick, min(values)), max(last_tick, max(values))
        y_pad = (upper - lower) * margin / (height - 2 * margin)
        axis.set_ylim(lower - y_pad, upper + y_pad)

    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        path = output_dir / f"{FIGURE_NAME}.{extension}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] / "derived" / "traj_profiles_v5.csv",
                        help="Path to traj_profiles_v5.csv (paper/derive_traj_profiles_v5.py)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    plot(read_profiles(args.profiles), args.output_dir)
