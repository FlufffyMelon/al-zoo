"""SI: the largest atomic DFT force of the conformations acquired by every run except the MVE family.

The MVE family is shown in the main text (fig3c_force_distribution.py); this figure repeats its protocol for
the other four panels, one per family: GOLF, LLPR, DE and the ensemble of heads. Every panel shows the filled
gray histogram of the 1999 start conformations of the test set (test_set.csv, initial_max_force_norm_ha_per_A;
the DFT label of conformation 1145 is excluded) and the two lines of the accepted conformations of the run over
all 10 AL cycles (replay_buffers.csv, max_force_norm_kcalmol_per_A / 627.509474): the solid line of the active
learning run and the dashed line of its paired random sampling (RS) run, both in the colours of Figs. 3-4
(GOLF and LLPR are paired with the RS run of the DimeNet++ baseline, gray; DE and the ensemble of heads with
their own RS runs). Histograms on a log x axis with 0.1-decade bins (33 of them, shared edges by all series),
normalised as a probability density per decade of the force, so that the areas are equal; one shared y scale
for all panels. Panel size and style follow
fig3c_force_distribution.py (Fig. 6 of the main text).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42   # TrueType fonts in the PDF (journal requirement)
plt.rcParams["ps.fonttype"] = 42
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT.parent / "AL_for_optim_bench" / "figures" / "si_force_distribution"

# Palette (AIRI brandbook 2022): light -- lines, normal -- marker fill, dark -- marker edge and error bars.
PAL = {
    "teal":   {"light": "#2FBEAD", "normal": "#188C87", "dark": "#005A60"},
    "gray":   {"light": "#909393", "normal": "#4A4A4A", "dark": "#161C27"},
    "blue":   {"light": "#57BBF3", "normal": "#2DAAF0", "dark": "#267FB4"},
    "red":    {"light": "#EB6971", "normal": "#E6434D", "dark": "#A83742"},
    "purple": {"light": "#B36BF3", "normal": "#A046F0", "dark": "#7739B4"},
    "skin":   {"light": "#D1A684", "normal": "#B0826A", "dark": "#8E5F44"},
}

SCALE = 1.44            # multiplies the panel dimensions, as in the other figures of the article
PANEL = (4 * SCALE, 2.5 * SCALE)   # one panel, inches -- the size of fig3c_force_distribution.py
DPI = 300
LABEL_FS = 14           # axis labels (one shared pair below and left of the grid)
TICK_FS = 12            # tick labels
TITLE_FS = 14           # panel titles, as the panel titles of Fig. 3b
LEGEND_FS = 12          # legend
LW = 2.5                # line width
MEW = 1.2               # outline width of the filled histogram
GRID_ALPHA = 0.5

HA2KCAL = 627.509474
BINS = np.arange(-3.1, 0.2001, 0.1)    # log10 of the force in Hartree/A, 0.1 decade bins (33 of them)

# title, active learning run_key, colour, paired random sampling run_key (dashed, in its family colour)
PANELS = [
    ("GOLF",              "golf_openff",  "skin",   "random_plain"),
    ("LLPR",              "llpr_energy",  "blue",   "random_plain"),
    ("DE",                "de",           "red",    "random_de"),
    ("Ensemble of heads", "ens_heads",    "purple", "random_ens_heads"),
]
RS_COLOUR = {"random_plain": "gray", "random_de": "red", "random_ens_heads": "purple"}

test_set = pd.read_csv(DATA / "test_set.csv")
test = test_set.loc[test_set.conformation_id.ne(1145), "initial_max_force_norm_ha_per_A"].to_numpy()
buf = pd.read_csv(DATA / "replay_buffers.csv", usecols=["run_key", "max_force_norm_kcalmol_per_A"])


def density(x):
    h, _ = np.histogram(np.log10(x), BINS)
    return h / (h.sum() * np.diff(BINS))


edges = 10 ** BINS
d_test = density(test)
dens = {"": d_test}
run_keys = sorted({al for _, al, _, _ in PANELS} | {rs for _, _, _, rs in PANELS})
for run_key in run_keys:
    acq = buf.loc[buf.run_key == run_key, "max_force_norm_kcalmol_per_A"].to_numpy() / HA2KCAL
    dens[run_key] = density(acq)
    print(f"{run_key:18s} n = {len(acq):4d}   median = {np.median(acq):.4f} Ha/A")
print(f"{'test_start':18s} n = {len(test):4d}   median = {np.median(test):.4f} Ha/A")

fig, axes = plt.subplots(2, 2, figsize=(2 * PANEL[0], 2 * PANEL[1]), dpi=DPI, sharex=True, sharey=True)
ymax = max(d.max() for d in dens.values())
for ax, (title, run_key, color, rs_key) in zip(axes.flat, PANELS):
    ax.stairs(d_test, edges, fill=True, color=PAL["gray"]["light"], alpha=0.55, zorder=2)
    ax.stairs(d_test, edges, color=PAL["gray"]["normal"], linewidth=MEW, zorder=3)
    ax.stairs(dens[run_key], edges, color=PAL[color]["normal"], linewidth=LW, zorder=4)
    ax.stairs(dens[rs_key], edges, color=PAL[RS_COLOUR[rs_key]]["dark"],
              linewidth=LW * 0.7, linestyle="--", zorder=5)
    ax.set_title(title, fontsize=TITLE_FS, pad=6)
    ax.set_xscale("log")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, ymax * 1.12)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
    ax.set_xticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"])
    ax.set_yticks((0, 1, 2, 3))
    ax.grid(alpha=GRID_ALPHA)
    ax.tick_params(labelsize=TICK_FS)

fig.supxlabel(r"$\max_i \|\mathbf{F}_i\|$ (Hartree/Å)", fontsize=LABEL_FS)   # one shared label pair, as in Fig. 6
fig.supylabel("Density per decade", fontsize=LABEL_FS)

handles = [Patch(facecolor=(*plt.matplotlib.colors.to_rgb(PAL["gray"]["light"]), 0.55),
                 edgecolor=PAL["gray"]["normal"], linewidth=MEW, label="Starting conformations"),
           Line2D([], [], color="0.35", linewidth=LW, linestyle="-", label="Active learning"),
           Line2D([], [], color="0.35", linewidth=LW * 0.7, linestyle="--", label="Random sampling")]
fig.legend(handles=handles, fontsize=LEGEND_FS, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0),
           frameon=False)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")
plt.savefig(OUT.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
print("saved", OUT.with_suffix(".pdf"))
