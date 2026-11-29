"""Round 4, task 4: the uncertainty itself along the DFT trajectories (MVE, three checkpoints).

Ten equal intervals of the normalized step t/(L-1) (the Fig. 5 protocol, exactly as in
paper/derive_traj_profiles.py). For every checkpoint: the median raw sigma_F,max in the interval and
the median of sigma/sigma_start (sigma_start = the value at step 0 of the same trajectory, as in
fig9_sigma_profile.py), with the 25-75% band of the raw sigma. The step-0 frames belong to the first
interval; the ratio variant is additionally computed with the step-0 frames removed and the curve
anchored at (0, 1), which is how fig9 draws it.

v3 rule: the trajectory of conformation 1145 is excluded (S1), 1999 trajectories remain.
Data: paper_data/al_paper_data_20261021/uncertainty_v2/dft_traj_sigma.parquet (needs pyarrow).
Output: paper/derived/round4_sigma_profile.csv + paper/figures/round4_sigma_profile.{png,pdf}.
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
CSV_OUT = ROOT / "derived" / "round4_sigma_profile.csv"
FIG_OUT = ROOT / "figures" / "round4_sigma_profile"

EXCLUDED = 1145
S_EDGES = np.linspace(0, 1, 11)
SIGMA = "sigma_F_max_kcalmolA"

CHECKPOINTS = [
    ("Pretrained MVE", "mve_N0", "#4A4A4A", "#161C27", "-"),
    ("After active learning", "mve_N5000", "#188C87", "#005A60", "-"),
    ("After random sampling", "random_mve_N5000", "#188C87", "#005A60", "--"),
]
SCALE = 1.44
FIGSIZE = (8 * SCALE, 2.7 * SCALE)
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


d = pd.read_parquet(UNC, columns=["checkpoint", "conformation_id", "step", "n_steps_traj", SIGMA],
                    filters=[("checkpoint", "in", [c[1] for c in CHECKPOINTS])])
d = d.loc[d.conformation_id.ne(EXCLUDED)].dropna()
d["rel"] = d.step / (d.n_steps_traj - 1)
d["bin"] = bin_index(d.rel.to_numpy(), S_EDGES)

# sigma normalized by the step-0 value of the same trajectory (within each checkpoint)
parts = []
for ck in sorted(d.checkpoint.unique()):
    sub = d[d.checkpoint == ck]
    s0 = sub[sub.step == 0].set_index("conformation_id")[SIGMA]
    parts.append(sub.assign(ratio=sub[SIGMA].to_numpy() / s0.loc[sub.conformation_id].to_numpy()))
d = pd.concat(parts)

rows = []
for label, ck, *_ in CHECKPOINTS:
    sub = d[d.checkpoint == ck]
    s_start = float(sub[sub.step == 0][SIGMA].median())
    for b in range(1, 11):
        g = sub[sub.bin == b]
        later = g[g.step > 0]
        rows.append(dict(checkpoint=ck, bin=b, bin_lo=S_EDGES[b - 1], bin_hi=S_EDGES[b],
                         n_frames=len(g),
                         sigma_median=g[SIGMA].median(),
                         sigma_q25=g[SIGMA].quantile(0.25), sigma_q75=g[SIGMA].quantile(0.75),
                         sigma_logmean=np.exp(np.log(g[SIGMA].to_numpy()).mean()),
                         ratio_median=g.ratio.median(),
                         ratio_median_later=later.ratio.median()))
    print(ck, f"median sigma at step 0: {s_start:.3f} kcal/(mol A); "
              f"bins 1..10 raw medians: " + " ".join(f"{v:.2f}" for v in
                                                    sub.groupby("bin")[SIGMA].median()))
t = pd.DataFrame(rows)
t.to_csv(CSV_OUT, index=False)
print("saved", CSV_OUT)

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, dpi=DPI)
x = 0.5 * (S_EDGES[:-1] + S_EDGES[1:])
ax = axes[0]
for label, ck, face, edge, ls in CHECKPOINTS:
    y = t[t.checkpoint == ck].sigma_median.to_numpy()
    lo = t[t.checkpoint == ck].sigma_q25.to_numpy()
    hi = t[t.checkpoint == ck].sigma_q75.to_numpy()
    ax.fill_between(x, lo, hi, color=face, alpha=0.15, linewidth=0, zorder=1)
    ax.plot(x, y, linestyle=ls, color=face, linewidth=LW, zorder=2, label=label)
    ax.plot(x, y, linestyle="none", marker="s", markersize=MS, markerfacecolor=face if ls != "--" else "white",
            markeredgecolor=edge, markeredgewidth=MEW, zorder=3)
ax.set_xlabel(r"Normalized step, $t/(L-1)$", fontsize=LABEL_FS)
ax.set_ylabel(r"$\sigma_F$, kcal mol$^{-1}$ Å$^{-1}$", fontsize=LABEL_FS)
ax.set_title("(a) Raw median with 25–75% band", fontsize=TICK_FS, loc="left")

ax = axes[1]
for label, ck, face, edge, ls in CHECKPOINTS:
    y = t[t.checkpoint == ck].ratio_median_later.to_numpy()
    xs = np.r_[0.0, x]
    ys = np.r_[1.0, y]
    ax.plot(xs, ys, linestyle=ls, color=face, linewidth=LW, zorder=2, label=label)
    ax.plot(xs, ys, linestyle="none", marker="s", markersize=MS,
            markerfacecolor=face if ls != "--" else "white", markeredgecolor=edge, markeredgewidth=MEW, zorder=3)
ax.axhline(1, color="#161C27", linewidth=1.5, linestyle=":", zorder=1)
ax.set_xlabel(r"Normalized step, $t/(L-1)$", fontsize=LABEL_FS)
ax.set_ylabel(r"$\sigma_F\,/\,\sigma_{F, s_0}$", fontsize=LABEL_FS)
ax.set_title(r"(b) Relative to $\sigma$ at the start geometry", fontsize=TICK_FS, loc="left")

for ax in axes:
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(alpha=GRID_ALPHA)
    ax.tick_params(labelsize=TICK_FS)
axes[0].set_ylim(0, None)
axes[1].set_ylim(0.4, 2.2)
axes[1].set_yticks([0.4, 0.8, 1.2, 1.6, 2.0])
fig.tight_layout()
fig.legend(*axes[0].get_legend_handles_labels(), fontsize=LEGEND_FS, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    p = FIG_OUT.with_suffix("." + ext)
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    print("saved", p)
plt.close(fig)
