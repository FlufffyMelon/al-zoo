"""Round 4, task 6: sigma differs between molecules far more than along one trajectory ("all frames").

The Fig. 8 view (paper/figures/fig8_sigma_spread.py) under the "all frames" protocol: every frame of
the 1999 DFT optimisation trajectories is used (v3 rule: the trajectory of conformation 1145 excluded,
S1), nothing is subsampled, pretrained checkpoints.
- Filled: across molecules, log10 sigma at the 1999 starting conformations minus its median.
- Outline: within trajectories, log10 sigma of every conformation minus the mean of log10 sigma over
  the same trajectory (its geometric mean level).
Two files: a single MVE panel and a 4-panel SI version for all methods. The script also prints the
standard deviations of both distributions and the resulting between-molecule variance share
eta2 = var_between / (var_between + mean within-variance), to be compared with the ANOVA eta^2 of
paper/derived/round4_eta2_allframes.py.

Data: paper_data/al_paper_data_20261021/uncertainty_v2/dft_traj_sigma.parquet (needs pyarrow).
Output: paper/figures/round4_sigma_spread_mve.{png,pdf}, paper/figures/round4_sigma_spread_all.{png,pdf},
        paper/derived/round4_sigma_spread_allframes.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]   # paper/
UNC = ROOT.parent / "paper_data" / "al_paper_data_20261021" / "uncertainty_v2" / "dft_traj_sigma.parquet"
CSV_OUT = ROOT / "derived" / "round4_sigma_spread_allframes.csv"
OUT_MVE = ROOT / "figures" / "round4_sigma_spread_mve"
OUT_ALL = ROOT / "figures" / "round4_sigma_spread_all"

EXCLUDED = 1145

# AIRI palette (as in fig8_sigma_spread.py)
PAL = {
    "teal":   {"light": "#2FBEAD", "normal": "#188C87", "dark": "#005A60"},
    "gray":   {"light": "#909393", "normal": "#4A4A4A", "dark": "#161C27"},
    "blue":   {"light": "#57BBF3", "normal": "#2DAAF0", "dark": "#267FB4"},
    "red":    {"light": "#EB6971", "normal": "#E6434D", "dark": "#A83742"},
    "purple": {"light": "#B36BF3", "normal": "#A046F0", "dark": "#7739B4"},
}
SCALE = 1.44
FIGSIZE = (4 * SCALE, 2.7 * SCALE)   # single-panel size; the 4-panel row is 2x wider
DPI = 300
LABEL_FS = 14
TICK_FS = 12
LEGEND_FS = 12
LW = 2.5
MEW = 1.2
GRID_ALPHA = 0.5

METHODS = [  # label, colour, checkpoint, sigma column (same order as fig8_sigma_spread.py)
    ("LLPR",              "blue",   "llpr_energy_N0", "sigma_E_kcalmol"),
    ("MVE",               "teal",   "mve_N0",         "sigma_F_max_kcalmolA"),
    ("DE",                "red",    "de_N0",          "sigma_F_max_kcalmolA"),
    ("Ensemble of heads", "purple", "ens_heads_N0",   "sigma_F_max_kcalmolA"),
]
LIM = 0.95
BINS = np.linspace(-LIM, LIM, 39)        # 38 bins of 0.05 dex
BW = BINS[1] - BINS[0]
DEX_TICKS = [-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9]   # tick positions on the log sigma axis, in dex

# ANOVA eta^2 of the pretrained checkpoints over all frames, from paper/derived/round4_eta2_allframes.csv
_eta2 = pd.read_csv(ROOT / "derived" / "round4_eta2_allframes.csv")
ETA2_LABEL = {label: f"{_eta2.loc[_eta2.checkpoint == ck, 'eta2_all_frames'].iloc[0]:.2f}"
              for label, _, ck, _ in METHODS}


def spread(ck, col):
    d = pd.read_parquet(UNC, columns=["checkpoint", "conformation_id", "step", col],
                        filters=[("checkpoint", "==", ck)])
    d = d.loc[d.conformation_id.ne(EXCLUDED)].dropna()
    ls = np.log10(d[col].to_numpy())
    trajs = d.conformation_id.to_numpy()
    start = ls[d.step.to_numpy() == 0]
    across = start - np.median(start)
    along = ls - pd.Series(ls).groupby(trajs).transform("mean").to_numpy()
    return across, along


stats, dists = [], {}
for label, color, ck, col in METHODS:
    across, along = spread(ck, col)
    sd_a, sd_l = across.std(ddof=1), along.std(ddof=1)
    eta2 = sd_a ** 2 / (sd_a ** 2 + sd_l ** 2)
    stats.append(dict(method=label, checkpoint=ck, sigma_column=col,
                      std_across_dex=sd_a, std_within_dex=sd_l,
                      eta2_from_spread=eta2))
    print(f"{label:18s} std across {sd_a:.3f} dex, std within {sd_l:.3f} dex -> "
          f"between share {eta2:.3f} (ANOVA eta^2 all frames: see round4_eta2_allframes.csv)")
    dists[label] = (color, across, along)

pd.DataFrame(stats).to_csv(CSV_OUT, index=False)
print("saved", CSV_OUT)


def normalized(label):
    """The two log sigma spreads of one method as a density (unit area) normalised further to its own
    maximum, so that both histograms peak at 1 and their shapes are visually comparable."""
    color, across, along = dists[label]
    h1, _ = np.histogram(across, BINS)
    h2, _ = np.histogram(along, BINS)
    to_density = lambda h: h / (h.sum() * BW)
    to_peak = lambda d: d / d.max()
    return color, to_peak(to_density(h1)), to_peak(to_density(h2))


def y_ticks(peak):
    """Nice tick values from 0 up to the density peak, three to four of them."""
    for step in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10):
        if peak <= 3.5 * step:
            return [i * step for i in range(int(peak / step) + 1)]
    return [0]


def draw(axes, order, peak, ylabel=True):
    flat = np.ravel(axes)
    for ax, label in zip(flat, order):
        color, d_across, d_along = normalized(label)
        ax.stairs(d_across, BINS, fill=True, color=PAL[color]["light"], zorder=2)
        ax.stairs(d_across, BINS, color=PAL[color]["dark"], linewidth=MEW, zorder=3)
        ax.stairs(d_along, BINS, color=PAL[color]["dark"], linewidth=LW, zorder=4)
        ax.text(0.03, 0.97, label, transform=ax.transAxes, fontsize=LEGEND_FS, va="top", ha="left")
        ax.text(0.97, 0.97, rf"$\eta^2 = {ETA2_LABEL[label]}$", transform=ax.transAxes,
                fontsize=LEGEND_FS, va="top", ha="right")
        ax.grid(alpha=GRID_ALPHA)
        ax.set_xlim(-LIM, LIM)
        ax.set_xticks(DEX_TICKS)
        ax.set_xticklabels([f"{t:g}" for t in DEX_TICKS])
        ax.set_ylim(0, peak * 1.15)
        ticks = y_ticks(peak)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.tick_params(labelsize=TICK_FS)
        ax.set_xlabel(r"$\log\sigma$", fontsize=LABEL_FS)
    if ylabel:
        flat[0].set_ylabel("Density, norm.", fontsize=LABEL_FS)


# (a) single MVE panel
fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
peak = max(d.max() for d in normalized("MVE")[1:])
draw([ax], ["MVE"], peak)
fig.tight_layout()
handles = [Patch(facecolor=PAL["teal"]["light"], edgecolor=PAL["teal"]["dark"], linewidth=MEW,
                 label="across molecules"),
           Patch(facecolor="white", edgecolor=PAL["teal"]["dark"], linewidth=LW,
                 label="within one trajectory")]
fig.legend(handles=handles, fontsize=LEGEND_FS, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.02))
OUT_MVE.parent.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    p = OUT_MVE.with_suffix("." + ext)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    print("saved", p)
plt.close(fig)

# (b) four panels for the SI, a 2x2 tile: every panel has the aspect of the single main-text panel
FIGSIZE_ALL = (2 * FIGSIZE[0], 2 * FIGSIZE[1])
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_ALL, dpi=DPI, sharex=True, sharey=True)
peak = max(d.max() for m in METHODS for d in normalized(m[0])[1:])
draw(axes, [m[0] for m in METHODS], peak, ylabel=False)   # one shared supylabel instead of per-panel labels
for ax_ in axes[0]:                     # shared x axis: label and ticks of the bottom row only
    ax_.set_xlabel("")
fig.supylabel("Density, norm.", fontsize=LABEL_FS)
fig.tight_layout(w_pad=0.6)
handles = [Patch(facecolor=PAL["gray"]["light"], edgecolor=PAL["gray"]["dark"], linewidth=MEW,
                 label="across molecules"),
           Patch(facecolor="white", edgecolor=PAL["gray"]["dark"], linewidth=LW,
                 label="within one trajectory")]
fig.legend(handles=handles, fontsize=LEGEND_FS, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
for ext in ("pdf", "png"):
    p = OUT_ALL.with_suffix("." + ext)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    print("saved", p)
plt.close(fig)
