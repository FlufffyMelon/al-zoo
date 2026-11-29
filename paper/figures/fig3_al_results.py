"""Fig. 3 (section 3.2): pct_success vs. DFT calculations for selected conformations, five approaches.

pct_success on the 2000-conformation test set (paper/derived/metrics_by_run.csv, definitions in
paper/derive_metrics.py). Random acquisition is NOT shown here (section 3.3). The force errors of the same
checkpoints are in the companion figure fig3b_mae_start_final.py.

Points are the evaluated checkpoints (0, 1000, ..., 5000 DFT calculations); lines are smoothing cubic splines
(scipy UnivariateSpline, not interpolating: s = n * sigma^2 with sigma ~ the evaluation noise of the metric), fitted
in u = log(N + N0) where the saturating curves are close to straight, so the spline does not oscillate.
The DE baseline (N = 0) is far below the axis (18.7 %, see Table 1): the spline is fitted through it as
for the other runs, so the DE line leaves the axes downwards near N = 0 and the point itself is outside the plot.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42   # TrueType fonts in the PDF (journal requirement)
plt.rcParams["ps.fonttype"] = 42
from matplotlib.lines import Line2D
from scipy.interpolate import UnivariateSpline

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT.parent / "AL_for_optim_bench" / "figures" / "fig3_al_results"

# Palette (AIRI brandbook 2022): light -- lines, normal -- marker fill, dark -- marker edge and error bars.
# teal (shifted one tone darker so that lines read on white), gray and skin are brandbook ramps;
# blue, red, purple are brandbook functional colours: light = 80% opacity on white, dark = 30% of Dark Blue #161C27.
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
X_SCALE = False         # True -> log x axis
Y_SCALE = False         # True -> log y axis



# label, run_key, colour, marker
RUNS = [
    ("GOLF",              "golf_openff", "skin",   "v"),
    ("LLPR",              "llpr_energy", "blue",   "D"),
    ("MVE",               "mve",         "teal",   "s"),
    ("DE",                "de",          "red",    "^"),
    ("Ensemble of heads", "ens_heads",   "purple", "P"),
]
COL, YLABEL, (y_min, y_max, ny), SIGMA = "success_pct", r"$\mathrm{pct}_{\mathrm{success}}$, %", (78, 94, 5), 0.4
x_min, x_max, nx = 0, 5000, 6                         # outer ticks and number of ticks
N0 = 150                                              # spline is fitted in u = log(N + N0)

summ = pd.read_csv(ROOT / "paper" / "derived" / "metrics_by_run.csv")   # see paper/derive_metrics.py

fig, ax = plt.subplots(1, 1, figsize=FIGSIZE, dpi=DPI)
ax.grid(alpha=GRID_ALPHA)
for label, run_key, color, marker in RUNS:
    d = summ[summ.run_key == run_key].sort_values("n_confs")
    xs, ys = d.n_confs.to_numpy(float), d[COL].to_numpy(float)   # DE at N = 0 stays in the fit and is clipped
    spl = UnivariateSpline(np.log(xs + N0), ys, k=3, s=len(xs) * SIGMA ** 2)
    grid = np.linspace(xs.min(), xs.max(), 300)
    ax.plot(grid, spl(np.log(grid + N0)), color=PAL[color]["light"], linestyle="-", linewidth=LW, zorder=2)
    ax.plot(xs, ys, linestyle="none", marker=marker, markersize=MS, markerfacecolor=PAL[color]["normal"],
            markeredgecolor=PAL[color]["dark"], markeredgewidth=MEW, zorder=3)
    print(f"{label:18s}", " ".join(f"{v:7.2f}" for v in ys))

ax.set_xlabel("DFT calculation attempts", fontsize=LABEL_FS)
ax.set_ylabel(YLABEL, fontsize=LABEL_FS)
ax.set_xscale("log" if X_SCALE else "linear")         # scale first: it resets the ticks
ax.set_yscale("log" if Y_SCALE else "linear")
ax.set_xticks((np.geomspace if X_SCALE else np.linspace)(x_min, x_max, nx))
ax.set_yticks((np.geomspace if Y_SCALE else np.linspace)(y_min, y_max, ny))
ax.tick_params(labelsize=TICK_FS)

fig.tight_layout()
handles = [Line2D([], [], color=PAL[c]["light"], linewidth=LW, marker=m, markersize=MS, markerfacecolor=PAL[c]["normal"],
                  markeredgecolor=PAL[c]["dark"], markeredgewidth=MEW, label=l) for l, _, c, m in RUNS]
fig.legend(handles=handles, fontsize=LEGEND_FS, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))

box = ax.get_position()                               # equal gap in inches on all four sides
w, h = box.width * FIGSIZE[0], box.height * FIGSIZE[1]
m = PAD * min(w, h)


def pad(lo, hi, size, log):
    k = m / (size - 2 * m)                            # gap / tick span, both in inches
    if log:
        r = (hi / lo) ** k
        return lo / r, hi * r
    d = (hi - lo) * k
    return lo - d, hi + d


ax.set_xlim(pad(x_min, x_max, w, X_SCALE))
ax.set_ylim(pad(y_min, y_max, h, Y_SCALE))

OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")
plt.savefig(OUT.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
print("saved", OUT.with_suffix(".pdf"))
