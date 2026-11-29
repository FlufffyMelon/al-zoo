r"""Fig. 3: force error of the models during active learning on the two test datasets.

Left ($\mathcal{D}_{\mathrm{test}}$): force MAE on the 1999 starting conformations
(paper/derived/valid_start_mae_by_run.csv); N = 0 is the pretrained model. Right ($\mathcal{D}_{\mathrm{opt}}$):
force MAE at the last conformations of the DFT optimization trajectories, the DFT reference minima
(paper/derived/d_opt_mae_by_run.py), at the evaluated checkpoints. Both panels share the y range. Random
sampling is NOT shown here.
Points are the evaluated checkpoints; lines are smoothing cubic splines (scipy UnivariateSpline, not
interpolating: s = n * sigma^2 with sigma ~ the evaluation noise of the MAE, ~2.5 % of the vertical span of
the panels), fitted in u = log(N + N0) where the saturating curves are close to straight, so the spline does
not oscillate (the mechanic of fig3_al_results.py, Fig. 2). The DE point at N = 0 in the right panel lies
above the frame: it stays in the fit and the curve leaves the axes upwards near N = 0.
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
OUT = ROOT.parent / "AL_for_optim_bench" / "figures" / "fig3b_mae_start_final"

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
mae = pd.read_csv(ROOT / "paper" / "derived" / "valid_start_mae_by_run.csv")
fin = pd.read_csv(ROOT / "paper" / "derived" / "d_opt_mae_by_run.csv")
# data, column, y label, panel title, y ticks, log y, linear fit
HA2KCAL = 627.509474  # forces are shown in 10^-3 Hartree/A
for _d in (mae, fin):
    _d["f_mae_1e3_ha_per_A"] = 1e3 * _d["f_mae_kcalmol_per_A"] / HA2KCAL
PANELS = [
    (mae, "f_mae_1e3_ha_per_A", r"MAE$_F$ ($10^{-3}$ Hartree/Å)",
     r"$\mathcal{D}_{\mathrm{test}}$", (0.3, 0.4, 0.5, 0.6, 0.7, 0.8), False, True),
    (fin, "f_mae_1e3_ha_per_A", r"MAE$_F$ ($10^{-3}$ Hartree/Å)",
     r"$\mathcal{D}_{\mathrm{opt}}$", (0.3, 0.4, 0.5, 0.6, 0.7, 0.8), False, True),
]
x_min, x_max, nx = 0, 5000, 6
N0 = 150                                              # spline is fitted in u = log(N + N0), as in Fig. 2
SIGMA = 0.012                                         # ~2.5 % of the ~0.5 x 1e-3 Ha/A vertical span

fig, axes = plt.subplots(1, 2, figsize=(2 * FIGSIZE[0], FIGSIZE[1]), dpi=DPI)
for ax, (src, col, ylabel, title, yticks, logy, fit) in zip(axes, PANELS):
    ax.grid(alpha=GRID_ALPHA)
    ax.set_title(title, fontsize=LABEL_FS, pad=10)
    for label, run_key, color, marker in RUNS:
        d = src[src.run_key == run_key].sort_values("n_confs")
        xs, ys = d.n_confs.to_numpy(float), d[col].to_numpy(float)
        if fit:
            spl = UnivariateSpline(np.log(xs + N0), ys, k=3, s=len(xs) * SIGMA ** 2)
            grid = np.linspace(x_min, x_max, 300)
            curve = spl(np.log(grid + N0))
        else:
            grid, curve = xs, ys
        ax.plot(grid, curve, color=PAL[color]["light"], linestyle="-", linewidth=LW, zorder=2)
        ax.plot(xs, ys, linestyle="none", marker=marker, markersize=MS, markerfacecolor=PAL[color]["normal"],
                markeredgecolor=PAL[color]["dark"], markeredgewidth=MEW, zorder=3)
        print(f"{col:22s} {label:18s}", " ".join(f"{v:6.3f}" for v in ys))
    ax.set_xlabel("DFT calculation attempts", fontsize=LABEL_FS)
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    ax.set_yscale("log" if logy else "linear")
    ax.set_xticks(np.linspace(x_min, x_max, nx))
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t:g}" for t in yticks])
    ax.minorticks_off()
    ax.tick_params(labelsize=TICK_FS)

fig.tight_layout()
handles = [Line2D([], [], color=PAL[c]["light"], linewidth=LW, marker=m, markersize=MS, markerfacecolor=PAL[c]["normal"],
                  markeredgecolor=PAL[c]["dark"], markeredgewidth=MEW, label=l) for l, _, c, m in RUNS]
fig.legend(handles=handles, fontsize=LEGEND_FS, loc="lower center", ncol=len(RUNS), bbox_to_anchor=(0.5, 1.0))

for ax, (src, col, ylabel, title, yticks, logy, fit) in zip(axes, PANELS):   # shared y range
    box = ax.get_position()                           # equal gap in inches on all four sides
    w, h = box.width * 2 * FIGSIZE[0], box.height * FIGSIZE[1]
    m = PAD * min(w, h)

    def pad(lo, hi, size, log):
        k = m / (size - 2 * m)
        if log:
            r = (hi / lo) ** k
            return lo / r, hi * r
        d = (hi - lo) * k
        return lo - d, hi + d

    ax.set_xlim(pad(x_min, x_max, w, False))
    ax.set_ylim(pad(min(yticks), max(yticks), h, logy))

for ax, tag in zip(axes, "ab"):                  # panel labels, as in fig4_random.py
    ax.text(-0.02, 1.03, f"({tag})", transform=ax.transAxes, fontsize=LABEL_FS, ha="right", va="bottom")

OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")
plt.savefig(OUT.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
print("saved", OUT.with_suffix(".pdf"))
