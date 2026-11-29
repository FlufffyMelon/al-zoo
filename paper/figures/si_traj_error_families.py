"""SI: force-error profiles along the DFT optimization trajectories, all three families in one figure.

A 3x2 grid over the FIVE normalized-step intervals t/(L-1) (centres 0.1, 0.3, 0.5, 0.7, 0.9; the v5 rule of
paper/derive_traj_profiles_v5.py): the left column shows the weighted median of the force error (each frame
inherits the weight 1/m of its conformation, m recounted on the merged intervals; the robust analogue of the
MAE), the right column the weighted median of the cosine similarity. One row per family: DimeNet++
(pretrained plain_N0, GOLF and LLPR after 5000 selected conformations), DE and the ensemble of heads
(pretrained and after 5000 selected conformations). The dashed open-marker curve of each row is random
sampling (RS) from the same baseline after 5000 conformations. Same v3 rule as Fig. 5: the DFT trajectory of
conformation 1145 is excluded, 1999 trajectories remain. The y ticks of each column are the same in all
three rows (0.3-0.9 x 10^-3 Hartree/A for the MedAE column, 0-1 for the cosine column), so the rows are
directly comparable. Points are the interval medians; lines are smoothing cubic splines (scipy
UnivariateSpline, not interpolating: s = n * sigma^2), fitted directly on the interval centres with the same
sigma per column as in fig_traj_error_mve_compare.py (Fig. 5). Replaces the three separate figures
si_traj_error_plain / _de / _ens_heads. The styles and colours follow those scripts and
fig_traj_error_mve_compare.py (Fig. 5 of the main text).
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
from matplotlib.lines import Line2D
from scipy.interpolate import UnivariateSpline

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT.parent / "AL_for_optim_bench" / "figures"
FIGURE_NAME = "si_traj_error_families"
SCALE = 1.44
# Three rows, each panel with the same aspect as the panels of fig_traj_error_mve_compare.py (Fig. 5):
# its axes boxes are 4.79 x 2.72 in (aspect 1.76); here the axes come out 4.70 x 2.64 in (aspect 1.78).
# In the SI the figure is placed at the text width (~6.3 in), giving ~5.4 in of height on the page.
FIGSIZE = (8 * SCALE, 6.875 * SCALE)
DPI = 300
LABEL_FS = 14
TICK_FS = 12
LEGEND_FS = 12
LINE_WIDTH = 2.5
MARKER_SIZE = 6.8
MARKER_EDGE_WIDTH = 1.2
GRID_ALPHA = 0.5
PAD = 0.08

# AIRI palette. Within a row the marker is the family one (o / ^ / P as in the three separate figures);
# the pretrained curve is gray, the AL curve is the family colour, and RS uses the dashed line and the
# open marker of the family colour, as in Fig. 5.
STYLE = {
    "plain_N0":               ("Pretrained",            "#909393", "#4A4A4A", "#161C27", "-"),
    "golf_openff_N5000":      ("GOLF, 5000",            "#D1A684", "#B0826A", "#8E5F44", "-"),
    "llpr_energy_N5000":      ("LLPR, 5000",            "#57BBF3", "#2DAAF0", "#267FB4", "-"),
    "random_plain_N5000":     ("After random sampling", "#909393", "white",   "#161C27", "--"),
    "de_N0":                  ("Pretrained",            "#909393", "#4A4A4A", "#161C27", "-"),
    "de_N5000":               ("DE, 5000",              "#EB6971", "#E6434D", "#A83742", "-"),
    "random_de_N5000":        ("After random sampling", "#EB6971", "white",   "#A83742", "--"),
    "ens_heads_N0":           ("Pretrained",            "#909393", "#4A4A4A", "#161C27", "-"),
    "ens_heads_N5000":        ("Ens. of heads, 5000",   "#B36BF3", "#A046F0", "#7739B4", "-"),
    "random_ens_heads_N5000": ("After random sampling", "#B36BF3", "white",   "#7739B4", "--"),
}

# row title, family marker, checkpoints in plotting order
ROWS = (
    ("DimeNet++",         "o", ("plain_N0", "golf_openff_N5000", "llpr_energy_N5000", "random_plain_N5000")),
    ("DE",                "^", ("de_N0", "de_N5000", "random_de_N5000")),
    ("Ensemble of heads", "P", ("ens_heads_N0", "ens_heads_N5000", "random_ens_heads_N5000")),
)

# column, scale, y label, y ticks (shared by all rows of the column), label every n-th tick, spline sigma
COLUMNS = (
    ("F_med_HaA", 1e3, "MedAE$_F$\n($10^{-3}$ Hartree/Å)", (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), 2, 0.010),
    ("F_cos_median", 1, "cos", (0, 0.25, 0.5, 0.75, 1), 1, 0.025),
)


def read_profiles(path):
    """v4 profiles of paper/derived/traj_profiles_v4.csv: the trajectory of conformation 1145 is excluded."""
    profiles = {checkpoint: [] for row in ROWS for checkpoint in row[2]}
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
    fig, axes = plt.subplots(3, 2, sharex=True, figsize=FIGSIZE, dpi=DPI)
    for r, (family, marker, checkpoints) in enumerate(ROWS):
        for c, (column, scale, ylabel, ticks, label_every, sigma) in enumerate(COLUMNS):
            axis = axes[r][c]
            axis.grid(alpha=GRID_ALPHA)
            for checkpoint in checkpoints:
                label, color, face, edge, linestyle = STYLE[checkpoint]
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
                    x, y, linestyle="none", marker=marker, markersize=MARKER_SIZE,
                    markerfacecolor=face, markeredgecolor=edge,
                    markeredgewidth=MARKER_EDGE_WIDTH, zorder=3,
                )
                print(f"{family:18s} {label:24s}", " ".join(f"{value:5.2f}" for value in y))
            axis.set_ylabel(ylabel, fontsize=LABEL_FS)
            axis.set_yticks(ticks, labels=[f"{tick:g}" if i % label_every == 0 else ""
                                           for i, tick in enumerate(ticks)])
            axis.minorticks_off()
            axis.tick_params(labelsize=TICK_FS)
            if r == 2:
                axis.set_xlabel(r"Normalized step, $t/(L-1)$", fontsize=LABEL_FS)
        axes[r][0].set_title(family, fontsize=LABEL_FS, loc="left", pad=6)

    fig.tight_layout()
    handles, seen = [], set()          # one legend entry per curve style, across the rows
    for _, _, checkpoints in ROWS:
        for checkpoint in checkpoints:
            label, color, _, _, linestyle = STYLE[checkpoint]
            if label in seen:
                continue
            seen.add(label)
            handles.append(Line2D([], [], color=color, linestyle=linestyle,
                                  linewidth=LINE_WIDTH, label=label))
    # order the legend: pretrained, the four AL curves, then the shared RS entry
    legend_order = ["Pretrained", "GOLF, 5000", "LLPR, 5000", "DE, 5000",
                    "Ens. of heads, 5000", "After random sampling"]
    handles.sort(key=lambda handle: legend_order.index(handle.get_label()))
    fig.legend(handles=handles, fontsize=LEGEND_FS, loc="lower center",
               ncol=len(handles), bbox_to_anchor=(0.5, 1.0))

    for axis in axes.flat:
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
