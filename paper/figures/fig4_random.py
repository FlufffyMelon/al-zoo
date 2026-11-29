"""Fig. (section 3.3): active learning versus random acquisition from the same baseline, two panels.

(a) Parity plot: each point is one evaluated checkpoint (1000, ..., 5000 added conformations); x = pct_success of the
    random-acquisition run from the same baseline, y = pct_success of the active learning run with the same number of
    added conformations. GOLF and LLPR are compared with random acquisition from the DimeNet++ baseline.
(b) pct_success after 5000 added conformations vs. the GPU cost of acquisition (threshold calibration + NNP
    optimizations during acquisition + LLPR covariance recompute, summed over the 10 cycles, times the number of GPUs;
    run_cost_summary.csv). Filled markers: active learning; open markers: random acquisition from the same baseline,
    coloured as that baseline (gray circle = DimeNet++).
Merged from fig5_random_parity.py and fig6_random_cost.py (27.10.2026). Metrics: paper/derived/metrics_by_run.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42   # TrueType fonts in the PDF (journal requirement)
plt.rcParams["ps.fonttype"] = 42
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT.parent / "AL_for_optim_bench" / "figures" / "fig4_random"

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
X_SCALE = False         # True -> log x axis
Y_SCALE = False         # True -> log y axis

# label, AL run_key, random run_key, colour, marker
RUNS = [
    ("GOLF",              "golf_openff", "random_plain",     "skin",   "v"),
    ("LLPR",              "llpr_energy", "random_plain",     "blue",   "D"),
    ("MVE",               "mve",         "random_mve",       "teal",   "s"),
    ("DE",                "de",          "random_de",        "red",    "^"),
    ("Ensemble of heads", "ens_heads",   "random_ens_heads", "purple", "P"),
]
# random runs in panel (b): run_key, colour, marker
RANDOM = [("random_plain", "gray", "o"), ("random_mve", "teal", "s"), ("random_de", "red", "^"),
          ("random_ens_heads", "purple", "P")]
N_SHOWN = [1000, 2000, 3000, 4000, 5000]

summ = pd.read_csv(ROOT / "paper" / "derived" / "metrics_by_run.csv")   # see paper/derive_metrics.py
cost = pd.read_csv(DATA / "run_cost_summary.csv").set_index("run_key")
cost["acq_gpu_h"] = (cost.calibration_h + cost.llpr_recompute_h + cost.rollout_h) * cost.n_gpus
s5 = summ[summ.n_confs == 5000].set_index("run_key")

W_A = FIGSIZE[1] + 0.9                       # square parity panel + room for its y label
fig, (axa, axb) = plt.subplots(1, 2, figsize=(W_A + FIGSIZE[0], FIGSIZE[1]), dpi=DPI,
                               gridspec_kw=dict(width_ratios=[W_A, FIGSIZE[0]]))

# (a) parity
lo, hi, n = 80, 96, 5
axa.grid(alpha=GRID_ALPHA)
axa.plot([lo - 10, hi + 10], [lo - 10, hi + 10], color=PAL["gray"]["dark"], linewidth=ELW, linestyle="--", zorder=1)
p = summ.pivot(index="run_key", columns="n_confs", values="success_pct")[N_SHOWN]
for label, al_key, rnd_key, color, marker in RUNS:
    axa.plot(p.loc[rnd_key], p.loc[al_key], linestyle="none", marker=marker, markersize=MS,
             markerfacecolor=PAL[color]["normal"], markeredgecolor=PAL[color]["dark"], markeredgewidth=MEW, zorder=3)
axa.set_xlabel(r"$\mathrm{pct}_{\mathrm{success}}$ RS, %", fontsize=LABEL_FS)
axa.set_ylabel(r"$\mathrm{pct}_{\mathrm{success}}$ AL, %", fontsize=LABEL_FS)
ticks = np.linspace(lo, hi, n)
axa.set_xticks(ticks)
axa.set_yticks(ticks)
axa.tick_params(labelsize=TICK_FS)
axa.set_aspect("equal")

# (b) cost
axb.grid(alpha=GRID_ALPHA)
for label, al_key, rnd_key, color, marker in RUNS:
    axb.scatter(cost.loc[al_key, "acq_gpu_h"], s5.loc[al_key, "success_pct"], s=(MS + MEW) ** 2, marker=marker,
                facecolors=PAL[color]["normal"], edgecolors=PAL[color]["dark"], linewidths=MEW, zorder=3)
for rnd_key, color, marker in RANDOM:
    axb.scatter(cost.loc[rnd_key, "acq_gpu_h"], s5.loc[rnd_key, "success_pct"], s=(MS + MEW) ** 2, marker=marker,
                facecolors="white", edgecolors=PAL[color]["dark"], linewidths=MEW, zorder=3)
axb.set_xscale("log")
axb.set_xlabel("Computational cost of selection, GPU-h", fontsize=LABEL_FS)
axb.set_ylabel(r"$\mathrm{pct}_{\mathrm{success}}$, %", fontsize=LABEL_FS)
x_min, x_max, nx = 0.1, 1000, 5
y_min, y_max, ny = 80, 96, 5
axb.set_xticks(np.geomspace(x_min, x_max, nx))
axb.set_yticks(np.linspace(y_min, y_max, ny))
axb.tick_params(labelsize=TICK_FS)

fig.tight_layout(w_pad=2.0)

# equal gaps between the outer ticks and the frame
box = axa.get_position()
w = min(box.width * fig.get_figwidth(), box.height * fig.get_figheight())
k = PAD * w / (w - 2 * PAD * w)
d = (hi - lo) * k
axa.set_xlim(lo - d, hi + d)
axa.set_ylim(lo - d, hi + d)

box = axb.get_position()
wb, hb = box.width * fig.get_figwidth(), box.height * fig.get_figheight()
m = PAD * min(wb, hb)
kx, ky = m / (wb - 2 * m), m / (hb - 2 * m)
r = (x_max / x_min) ** kx
axb.set_xlim(x_min / r, x_max * r)
dy = (y_max - y_min) * ky
axb.set_ylim(y_min - dy, y_max + dy)

for ax, tag in ((axa, "a"), (axb, "b")):
    ax.text(-0.02, 1.03, f"({tag})", transform=ax.transAxes, fontsize=LABEL_FS, ha="right", va="bottom")

handles = [Line2D([], [], linestyle="none", marker=m_, markersize=MS, markerfacecolor=PAL[c]["normal"],
                  markeredgecolor=PAL[c]["dark"], markeredgewidth=MEW, label=l) for l, _, _, c, m_ in RUNS]
handles.append(Line2D([], [], linestyle="none", marker="o", markersize=MS, markerfacecolor="white",
                      markeredgecolor=PAL["gray"]["dark"], markeredgewidth=MEW, label="DimeNet++"))
legend = fig.legend(handles=handles, fontsize=LEGEND_FS, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 1.0),
           handletextpad=0.3, columnspacing=1.2)

OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")
plt.savefig(OUT.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
print("saved", OUT.with_suffix(".pdf"))
for label, al_key, rnd_key, *_ in RUNS:
    print(f"{label:18s} AL {s5.loc[al_key,'success_pct']:.2f} ({cost.loc[al_key,'acq_gpu_h']:.1f} h)  random {s5.loc[rnd_key,'success_pct']:.2f} ({cost.loc[rnd_key,'acq_gpu_h']:.2f} h)")
    print("   per-N diff", (p.loc[al_key]-p.loc[rnd_key]).round(2).tolist())
