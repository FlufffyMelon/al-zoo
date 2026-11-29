"""Round 4, task 3: Spearman rho(sigma, err) profile along the DFT trajectories, Fig. 5 style.

Ten equal intervals of the normalized step t/(L-1) (edges np.linspace(0, 1, 11), exactly the protocol
of paper/derive_traj_profiles.py). In every interval one *pooled* Spearman rho between the matched
uncertainty and error over all conformations of the interval (MVE, checkpoints pretrained, AL@5000,
RS@5000). A secondary, trajectory-balanced statistic is stored too: the median over trajectories of
the within-trajectory rho computed on the frames the trajectory contributes to the interval
(trajectories with fewer than 3 frames in the interval are skipped).

v3 rule: the trajectory of conformation 1145 is excluded (S1), 1999 trajectories remain.
Data: paper_data/al_paper_data_20261021/uncertainty_v2/dft_traj_sigma.parquet (needs pyarrow).
Output: paper/derived/round4_corr_profile.csv + paper/figures/round4_corr_profile.{png,pdf}.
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
CSV_OUT = ROOT / "derived" / "round4_corr_profile.csv"
FIG_OUT = ROOT / "figures" / "round4_corr_profile"

EXCLUDED = 1145
S_EDGES = np.linspace(0, 1, 11)
MIN_FRAMES_BALANCED = 3

# label, checkpoint (colors/marker follow fig_traj_error_mve_compare.py, Fig. 5 of the main text)
CHECKPOINTS = [
    ("Pretrained MVE", "mve_N0", "#4A4A4A", "#161C27", "-"),
    ("After active learning", "mve_N5000", "#188C87", "#005A60", "-"),
    ("After random sampling", "random_mve_N5000", "#188C87", "#005A60", "--"),
]
SCALE = 1.44
FIGSIZE = (4 * SCALE, 2.7 * SCALE)
DPI = 300
LABEL_FS = 14
TICK_FS = 12
LEGEND_FS = 12
LW = 2.5
MS = 6.8
MEW = 1.2
GRID_ALPHA = 0.5


def bin_index(x, edges):
    i = np.searchsorted(edges, x, side="right")
    i[x == edges[-1]] = len(edges) - 1
    return i


def pooled_rho(x, y):
    x, y = pd.Series(x), pd.Series(y)
    return float(x.rank().corr(y.rank()))


d = pd.read_parquet(UNC, columns=["checkpoint", "conformation_id", "step", "n_steps_traj",
                                  "sigma_F_max_kcalmolA", "err_F_max_kcalmolA"],
                    filters=[("checkpoint", "==", "mve_N0")])
cks = [c[1] for c in CHECKPOINTS]
d = pd.concat([d, pd.read_parquet(UNC, columns=["checkpoint", "conformation_id", "step", "n_steps_traj",
                                               "sigma_F_max_kcalmolA", "err_F_max_kcalmolA"],
                                 filters=[("checkpoint", "in", cks[1:])])], ignore_index=True)
d = d.loc[d.conformation_id.ne(EXCLUDED)].dropna()
d["rel"] = d.step / (d.n_steps_traj - 1)          # float64, exactly the Fig. 5 protocol
d["bin"] = bin_index(d.rel.to_numpy(), S_EDGES)

rows = []
for ck in cks:
    sub = d[d.checkpoint == ck]
    for b in range(1, 11):
        g = sub[sub.bin == b]
        # balanced variant: per-trajectory rho inside the interval
        grp = g.groupby("conformation_id")
        bal = []
        for cid, h in grp:
            if len(h) >= MIN_FRAMES_BALANCED:
                r = pooled_rho(h.sigma_F_max_kcalmolA, h.err_F_max_kcalmolA)
                if np.isfinite(r):
                    bal.append(r)
        rows.append(dict(checkpoint=ck, bin=b, bin_lo=S_EDGES[b - 1], bin_hi=S_EDGES[b],
                         n_frames=len(g), n_trajectories=g.conformation_id.nunique(),
                         pooled_rho=pooled_rho(g.sigma_F_max_kcalmolA, g.err_F_max_kcalmolA),
                         balanced_rho_median=float(np.median(bal)), n_trajectories_balanced=len(bal)))
t = pd.DataFrame(rows)
t.to_csv(CSV_OUT, index=False)
print(t.round(3).to_string(index=False))
print("saved", CSV_OUT)

# check: pooled rho over all frames must reproduce Part A of UNCERTAINTY_SUMMARY.md
for ck in cks:
    sub = d[d.checkpoint == ck]
    print(f"check pooled rho, all frames, {ck}: {pooled_rho(sub.sigma_F_max_kcalmolA, sub.err_F_max_kcalmolA):.2f}")

fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
x = 0.5 * (S_EDGES[:-1] + S_EDGES[1:])
for label, ck, face, edge, ls in CHECKPOINTS:
    y = t[t.checkpoint == ck].pooled_rho.to_numpy()
    ax.plot(x, y, linestyle=ls, color=face, linewidth=LW, zorder=2, label=label)
    ax.plot(x, y, linestyle="none", marker="s", markersize=MS, markerfacecolor=face if ls != "--" else "white",
            markeredgecolor=edge, markeredgewidth=MEW, zorder=3)
ax.set_xlabel(r"Normalized step, $t/(L-1)$", fontsize=LABEL_FS)
ax.set_ylabel(r"Pooled $\rho(\sigma_F, e_F)$", fontsize=LABEL_FS)
ax.set_xlim(-0.03, 1.03)
ax.set_ylim(0, 1)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.grid(alpha=GRID_ALPHA)
ax.tick_params(labelsize=TICK_FS)
fig.tight_layout()
fig.legend(*ax.get_legend_handles_labels(), fontsize=LEGEND_FS, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    p = FIG_OUT.with_suffix("." + ext)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    print("saved", p)
plt.close(fig)
