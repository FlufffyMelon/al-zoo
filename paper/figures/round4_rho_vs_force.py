"""Round 4, task 2: does the sigma/error correlation collapse as the DFT force vanishes?

Hypothesis: Spearman rho(sigma, err) decreases towards the minimum, where the forces are small.
Three views, all on the DFT reference trajectories (1999 trajectories, the trajectory of conformation
1145 excluded, S1; the matched pair sigma_F,max vs err_F,max, as in Table 4):

(a) scatter: one point per trajectory, x = the trajectory's force scale (max over its frames of the
    max atomic DFT force; the same point indexed by the start-geometry force is used for the variant),
    y = within-trajectory rho over all frames of that trajectory;
(b) the same cloud as a 2D density heatmap;
(c) pooled: all 115,424 conformations in bins of the max atomic DFT force (0.5 decades), one pooled
    Spearman rho per bin.

DE and the ensemble of heads repeat panel (c) (CSV only, the figure keeps MVE).
Data: paper_data/al_paper_data_20261021/uncertainty_v2/dft_traj_sigma.parquet (needs pyarrow).
Output: paper/figures/round4_rho_vs_force.{png,pdf} + paper/derived/round4_rho_vs_force.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

ROOT = Path(__file__).resolve().parents[1]   # paper/
UNC = ROOT.parent / "paper_data" / "al_paper_data_20261021" / "uncertainty_v2" / "dft_traj_sigma.parquet"
CSV_OUT = ROOT / "derived" / "round4_rho_vs_force.csv"
FIG_OUT = ROOT / "figures" / "round4_rho_vs_force"

EXCLUDED = 1145
U_COL, E_COL, F_COL = "sigma_F_max_kcalmolA", "err_F_max_kcalmolA", "f_dft_max_atom_kcalmolA"

# AIRI palette, marker styles follow fig_traj_error_mve_compare.py
PAL = {
    "teal":   {"light": "#2FBEAD", "normal": "#188C87", "dark": "#005A60"},
    "gray":   {"light": "#909393", "normal": "#4A4A4A", "dark": "#161C27"},
    "blue":   {"light": "#57BBF3", "normal": "#2DAAF0", "dark": "#267FB4"},
    "red":    {"light": "#EB6971", "normal": "#E6434D", "dark": "#A83742"},
    "purple": {"light": "#B36BF3", "normal": "#A046F0", "dark": "#7739B4"},
}
SCALE = 1.44
FIGSIZE = (12 * SCALE, 2.7 * SCALE)
DPI = 300
LABEL_FS = 14
TICK_FS = 12
LEGEND_FS = 12
LW = 2.5
MS = 6.8
MEW = 1.2
GRID_ALPHA = 0.5

BIN_EDGES = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5])  # decades of f_dft_max
MIN_BIN_N = 30

# checkpoints computed for the CSV; the first three are also drawn
CHECKPOINTS = ["mve_N0", "mve_N5000", "random_mve_N5000", "de_N0", "de_N5000",
               "ens_heads_N0", "ens_heads_N5000"]


def load(ck):
    d = pd.read_parquet(UNC, columns=["checkpoint", "conformation_id", "step", "n_steps_traj", U_COL, E_COL, F_COL],
                        filters=[("checkpoint", "==", ck)])
    return d.loc[d.conformation_id.ne(EXCLUDED)].dropna()


def within_traj_rho(df):
    """Spearman rho inside every trajectory over all its frames (algebra of Table 4)."""
    group = df.conformation_id
    ranks = df.groupby(group)[[U_COL, E_COL]].rank()
    ranks -= ranks.groupby(group).transform("mean")
    cross = (ranks.iloc[:, 0] * ranks.iloc[:, 1]).groupby(group).sum()
    squares = ranks.pow(2).groupby(group).sum()
    return cross / np.sqrt(squares.iloc[:, 0] * squares.iloc[:, 1])


def pooled_rho(x, y):
    x, y = pd.Series(x), pd.Series(y)
    return float(x.rank().corr(y.rank()))


def binned_rho(df):
    """Pooled Spearman rho in 0.5-decade bins of the max atomic DFT force."""
    x = np.log10(df[F_COL].to_numpy())
    b = np.digitize(x, BIN_EDGES)          # bin i holds BIN_EDGES[i-1] < x <= BIN_EDGES[i]
    rows = []
    for i in range(1, len(BIN_EDGES)):
        m = b == i
        n = int(m.sum())
        row = dict(bin=i - 1, f_lo=10 ** BIN_EDGES[i - 1], f_hi=10 ** BIN_EDGES[i],
                   log_center=0.5 * (BIN_EDGES[i - 1] + BIN_EDGES[i]), n=n)
        row["pooled_rho"] = pooled_rho(df[U_COL].to_numpy()[m], df[E_COL].to_numpy()[m]) if n >= MIN_BIN_N else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


rows, per_traj, traj_x = [], {}, {}
for ck in CHECKPOINTS:
    d = load(ck)
    rho_t = within_traj_rho(d)
    step, nst = d.step.to_numpy(), d.n_steps_traj.to_numpy()
    logf = np.log10(d[F_COL].to_numpy())
    grp = pd.Series(logf).groupby(d.conformation_id.to_numpy())
    fmax_traj = grp.max()                                    # force scale: max over the trajectory
    fmean_traj = grp.mean()                                  # variant: typical level along the trajectory
    f0 = pd.Series(logf[step == 0]).set_axis(pd.Index(d.conformation_id.to_numpy()[step == 0]))
    common = rho_t.index.intersection(fmax_traj.index)
    rows.append(dict(checkpoint=ck,
                     pooled_rho_all=pooled_rho(d[U_COL], d[E_COL]),
                     rho_vs_fmax_traj=pooled_rho(fmax_traj.loc[common], rho_t.loc[common]),
                     rho_vs_fmean_traj=pooled_rho(fmean_traj.loc[common], rho_t.loc[common]),
                     rho_vs_f_start=pooled_rho(f0.loc[common], rho_t.loc[common])))
    if ck.startswith("mve"):
        per_traj[ck] = rho_t
        traj_x[ck] = (fmax_traj, fmean_traj, f0)
    br = binned_rho(d)
    br.insert(0, "checkpoint", ck)
    br["rho_vs_fmax_traj"] = rows[-1]["rho_vs_fmax_traj"]
    br["rho_vs_fmean_traj"] = rows[-1]["rho_vs_fmean_traj"]
    br["rho_vs_f_start"] = rows[-1]["rho_vs_f_start"]
    if ck == CHECKPOINTS[0]:
        binned_all = br
    else:
        binned_all = pd.concat([binned_all, br], ignore_index=True)
    print(ck, f"pooled rho all frames {rows[-1]['pooled_rho_all']:.2f} | "
              f"rho(log F_char, rho_traj) {rows[-1]['rho_vs_fmax_traj']:+.2f} | "
              f"rho(<log F>, rho_traj) {rows[-1]['rho_vs_fmean_traj']:+.2f} | "
              f"rho(log F_start, rho_traj) {rows[-1]['rho_vs_f_start']:+.2f}")

t = pd.DataFrame(rows)
binned_all.to_csv(CSV_OUT, index=False)
t.to_csv(ROOT / "derived" / "round4_rho_vs_force_summary.csv", index=False)
print("\nbinned pooled rho:")
print(binned_all.pivot_table(index="checkpoint", columns="bin", values="pooled_rho").round(2).to_string())
print("\nbin ranges (kcal mol^-1 A^-1) and frame counts (mve_N0):")
b0 = binned_all[binned_all.checkpoint == CHECKPOINTS[0]]
for _, r in b0.iterrows():
    print(f"  bin {int(r.bin)}: {r.f_lo:.3f} - {r.f_hi:.3f}  n={int(r.n)}")
q = per_traj[CHECKPOINTS[0]].quantile([0, .25, .5, .75, 1])
print(f"\nwithin-trajectory rho ({CHECKPOINTS[0]}): quartiles {q.round(2).to_dict()}, "
      f"share negative: {float((per_traj[CHECKPOINTS[0]] < 0).mean()):.3f}")
print("saved", CSV_OUT)

# ------------------------------ figure ------------------------------
rho_t = per_traj["mve_N0"]
fmax_traj, fmean_traj, f0 = traj_x["mve_N0"]
common = rho_t.index.intersection(fmax_traj.index)
x_char = fmax_traj.loc[common].to_numpy()      # log10, max over the trajectory
y = rho_t.loc[common].to_numpy()

fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, dpi=DPI)
ax = axes[0]
ax.scatter(x_char, y, s=10, alpha=0.30, color=PAL["teal"]["normal"], edgecolors="none", zorder=2)
ax.grid(alpha=GRID_ALPHA)
ax.set_xlabel(r"Force scale of trajectory, $\log_{10}\,\max_s \max_i \|F_i\|$ (kcal mol$^{-1}$ Å$^{-1}$)", fontsize=LABEL_FS)
ax.set_ylabel(r"Within-trajectory $\rho$", fontsize=LABEL_FS)
ax.set_title("(a) One point per trajectory (1999)", fontsize=TICK_FS, loc="left")

ax = axes[1]
hb = ax.hexbin(x_char, y, gridsize=(14, 22), mincnt=1, bins="log", cmap="viridis",
               extent=[1.4, 3.7, -1.05, 1.05], linewidths=0.2, edgecolors="face")
cb = fig.colorbar(hb, ax=ax, pad=0.02)
cb.set_label("Trajectories", fontsize=TICK_FS)
cb.ax.tick_params(labelsize=TICK_FS)
ax.grid(alpha=GRID_ALPHA)
ax.set_xlabel(r"Force scale of trajectory, $\log_{10}\,\max_s \max_i \|F_i\|$", fontsize=LABEL_FS)
ax.set_title("(b) Density of the same cloud", fontsize=TICK_FS, loc="left")

ax = axes[2]
mve_style = {
    "mve_N0": dict(color=PAL["gray"]["dark"], marker="s", label="Pretrained MVE", ls="-"),
    "mve_N5000": dict(color=PAL["teal"]["normal"], marker="s", label="After active learning", ls="-"),
    "random_mve_N5000": dict(color=PAL["teal"]["dark"], marker="s", label="After random sampling", ls="--"),
}
for ck, st in mve_style.items():
    b = binned_all[binned_all.checkpoint == ck]
    m = b.pooled_rho.notna()
    ax.plot(b.log_center[m], b.pooled_rho[m], linestyle=st["ls"], color=st["color"], linewidth=LW, zorder=2)
    ax.plot(b.log_center[m], b.pooled_rho[m], linestyle="none", marker=st["marker"], markersize=MS,
            markerfacecolor=st["color"], markeredgecolor=st["color"], markeredgewidth=MEW, zorder=3, label=st["label"])
ax.grid(alpha=GRID_ALPHA)
ax.set_xlabel(r"$\log_{10}\,\max_i \|F_i^{\mathrm{DFT}}\|$ of the bin (kcal mol$^{-1}$ Å$^{-1}$)", fontsize=LABEL_FS)
ax.set_title(r"(c) Pooled $\rho(\sigma_F, e_F)$ per bin, all frames", fontsize=TICK_FS, loc="left")

for ax in axes:
    ax.tick_params(labelsize=TICK_FS)
axes[0].set_xlim(1.4, 3.7)
axes[1].set_xlim(1.4, 3.7)
axes[0].set_xticks([1.5, 2, 2.5, 3, 3.5])
axes[1].set_xticks([1.5, 2, 2.5, 3, 3.5])
axes[0].set_xticklabels(["30", "100", "300", "1000", ""])
axes[1].set_xticklabels(["30", "100", "300", "1000", ""])
axes[0].set_ylim(-1.05, 1.05)
axes[0].set_yticks([-1, -0.5, 0, 0.5, 1])
axes[2].set_ylim(-0.1, 1.0)
axes[2].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axes[2].set_xticks([-2, -1, 0, 1, 2, 3])
axes[2].set_xticklabels(["0.01", "0.1", "1", "10", "100", "1000"])
axes[2].legend(fontsize=LEGEND_FS, loc="lower right", framealpha=0.9)

fig.tight_layout(w_pad=1.0)
FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    p = FIG_OUT.with_suffix("." + ext)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    print("saved", p)
plt.close(fig)
