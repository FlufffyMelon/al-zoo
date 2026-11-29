"""Fig. (section 3.4, acquired conformations): the conformations acquired by active learning lie much closer to energy minima than the test
start conformations.

Quantity: max over atoms of the norm of the DFT force, max_i ||F_i||, in kcal/(mol A).
- Filled gray: the 2000 start conformations of the test set (test_set.csv, initial_max_force_norm_ha_per_A). They are
  distributed like the training set D_0 (section 3.1).
- Teal line: the conformations acquired by MVE active learning over all 10 cycles (replay_buffers.csv, run_key = mve,
  max_force_norm_kcalmol_per_A; DFT forces of the acquired conformations).
Histograms on a log x axis, normalised as a probability density per decade of the force, so that the areas are equal.
- Dashed teal line: the conformations acquired by random acquisition from the same MVE baseline (run_key = random_mve).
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
OUT = ROOT.parent / "AL_for_optim_bench" / "figures" / "fig3c_force_distribution"

# Palette (AIRI brandbook 2022): light -- lines, normal -- marker fill, dark -- marker edge and error bars.
PAL = {
    "teal":   {"light": "#2FBEAD", "normal": "#188C87", "dark": "#005A60"},
    "gray":   {"light": "#909393", "normal": "#4A4A4A", "dark": "#161C27"},
    "blue":   {"light": "#57BBF3", "normal": "#2DAAF0", "dark": "#267FB4"},
    "red":    {"light": "#EB6971", "normal": "#E6434D", "dark": "#A83742"},
    "purple": {"light": "#B36BF3", "normal": "#A046F0", "dark": "#7739B4"},
    "skin":   {"light": "#D1A684", "normal": "#B0826A", "dark": "#8E5F44"},
}

SCALE = 1.44            # multiplies both FIGSIZE dimensions
FIGSIZE = (4 * SCALE, 2.5 * SCALE) # inches, at SCALE = 1
DPI = 300
LABEL_FS = 14           # axis labels
TICK_FS = 12            # tick labels
LEGEND_FS = 12          # legend
LW = 2.5                # line width
MS = 6.8                # marker size (+ edge = 8 pt in total)
MEW = 1.2               # marker edge width
ELW = 1.5               # error bar width
CAPSIZE = 4             # error bar cap
GRID_ALPHA = 0.5
PAD = 0.08              # gap between the outer ticks and the frame, fraction of the shorter side of the axes box
X_SCALE = True          # True -> log x axis
Y_SCALE = False         # True -> log y axis

HA2KCAL = 627.509474
BINS = np.arange(-3.1, 0.2001, 0.05)    # log10 of the force in Hartree/A, 0.05 decade bins

test_set = pd.read_csv(DATA / "test_set.csv")
test = test_set.loc[test_set.conformation_id.ne(1145), "initial_max_force_norm_ha_per_A"].to_numpy()
buf = pd.read_csv(DATA / "replay_buffers.csv", usecols=["run_key", "max_force_norm_kcalmol_per_A"])
acq = buf.loc[buf.run_key == "mve", "max_force_norm_kcalmol_per_A"].to_numpy() / HA2KCAL
rnd = buf.loc[buf.run_key == "random_mve", "max_force_norm_kcalmol_per_A"].to_numpy() / HA2KCAL


def density(x):
    h, _ = np.histogram(np.log10(x), BINS)
    return h / (h.sum() * np.diff(BINS))


fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
edges = 10 ** BINS
d_test, d_acq, d_rnd = density(test), density(acq), density(rnd)
ax.stairs(d_test, edges, fill=True, color=PAL["gray"]["light"], alpha=0.55, zorder=2)
ax.stairs(d_test, edges, color=PAL["gray"]["normal"], linewidth=MEW, zorder=3)
ax.stairs(d_acq, edges, color=PAL["teal"]["normal"], linewidth=LW, zorder=4)
ax.stairs(d_rnd, edges, color=PAL["teal"]["dark"], linewidth=LW * 0.7, linestyle="--", zorder=5)

ax.set_xscale("log")
ax.set_xlim(edges[0], edges[-1])
ax.set_ylim(0, max(d_test.max(), d_acq.max(), d_rnd.max()) * 1.12)
ax.grid(alpha=GRID_ALPHA)
ax.tick_params(labelsize=TICK_FS)
ax.set_xlabel(r"$\max_i \|\mathbf{F}_i\|$ (Hartree/Å)", fontsize=LABEL_FS)
ax.set_ylabel("Density per decade", fontsize=LABEL_FS)

handles = [Patch(facecolor=(*plt.matplotlib.colors.to_rgb(PAL["gray"]["light"]), 0.55),
                 edgecolor=PAL["gray"]["normal"], linewidth=MEW, label=r"$\mathcal{D}_{\mathrm{test}}$"),
           Line2D([], [], color=PAL["teal"]["normal"], linewidth=LW, label="MVE"),
           Line2D([], [], color=PAL["teal"]["dark"], linewidth=LW * 0.7, linestyle="--", label="RS")]
legend = ax.legend(handles=handles, fontsize=LEGEND_FS, loc="upper left", frameon=False)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")
plt.savefig(OUT.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
print("saved", OUT.with_suffix(".pdf"), "median test", np.median(test), "median acq", np.median(acq), "median rnd", np.median(rnd), len(acq), len(rnd))
