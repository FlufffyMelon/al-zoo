"""Round 4, task 5: between-trajectory share of the variance of log sigma, ALL frames.

eta^2 = SS_between / SS_total of log(sigma) over all 115,424 conformations of the 1999 DFT
optimization trajectories (v3 rule: the trajectory of conformation 1145 excluded, S1; nothing is
subsampled), groups = trajectories. This is the one-way ANOVA eta-squared (the correlation ratio
squared), the population analogue of the ICC(1) reported in uncertainty_v2/UNCERTAINTY_SUMMARY.md.
Published values (Part A there, "between (all)") use 2000 trajectories and the same definition, so
they should match to ~0.01.

As a check the script recomputes the published 9-steps-per-trajectory subsampled value
(paper/derive_uq_variance_share.py) and compares with paper/derived/uq_variance_share_v3.csv.

Data: paper_data/al_paper_data_20261021/uncertainty_v2/dft_traj_sigma.parquet (needs pyarrow).
Output: paper/derived/round4_eta2_allframes.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]   # paper/
DATA = ROOT.parent / "paper_data" / "al_paper_data_20261021"
UNC = DATA / "uncertainty_v2" / "dft_traj_sigma.parquet"
OUT = ROOT / "derived" / "round4_eta2_allframes.csv"

EXCLUDED = 1145

# checkpoint -> sigma column; published "between (all)" from UNCERTAINTY_SUMMARY.md Part A for the check
CHECKPOINTS = {
    "mve_N0":       ("sigma_F_max_kcalmolA", 0.86),
    "de_N0":        ("sigma_F_max_kcalmolA", 0.87),
    "ens_heads_N0": ("sigma_F_max_kcalmolA", 0.89),
    "llpr_energy_N0": ("sigma_E_kcalmol", 0.92),
    "mve_N5000":       ("sigma_F_max_kcalmolA", 0.77),
    "de_N5000":        ("sigma_F_max_kcalmolA", 0.74),
    "ens_heads_N5000": ("sigma_F_max_kcalmolA", 0.69),
    "llpr_energy_N5000_refit": ("sigma_E_kcalmol", 0.90),
    "random_mve_N5000":       ("sigma_F_max_kcalmolA", 0.79),
    "random_de_N5000":        ("sigma_F_max_kcalmolA", 0.77),
    "random_ens_heads_N5000": ("sigma_F_max_kcalmolA", 0.73),
    "random_plain_N5000":     ("sigma_E_kcalmol", 0.92),
}
SIGMA_COLS = ["sigma_F_max_kcalmolA", "sigma_E_kcalmol"]

frames = pd.read_parquet(UNC, columns=["checkpoint", "conformation_id", *SIGMA_COLS])


def eta2_all_frames(df, sigma_col):
    """SS_between / SS_total of log(sigma) over every conformation, groups = trajectories."""
    x = np.log(df[sigma_col].to_numpy())
    g = df.conformation_id.to_numpy()
    grand = x.mean()
    ss_total = ((x - grand) ** 2).sum()
    means = pd.Series(x).groupby(g).mean()
    sizes = pd.Series(x).groupby(g).size()
    ss_between = (sizes.to_numpy() * (means.to_numpy() - grand) ** 2).sum()
    return ss_between / ss_total, len(df), len(means)


rows = []
for ck, (col, published) in CHECKPOINTS.items():
    d = frames[frames.checkpoint == ck][["conformation_id", col]].dropna()
    d = d[d.conformation_id != EXCLUDED]
    share, n, n_traj = eta2_all_frames(d, col)
    rows.append(dict(checkpoint=ck, sigma_column=col, eta2_all_frames=share,
                     n_frames=n, n_trajectories=n_traj, published_between_all=published))
    print(f"{ck:24s} eta^2 (all frames) = {share:.3f}   (published 'between (all)': {published:.2f})   "
          f"[{n} frames, {n_traj} trajectories]")

t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT, index=False)
print("saved", OUT)

# check against the published 9-step subsampled value (should be within ~0.01)
try:
    pub = pd.read_csv(ROOT / "derived" / "uq_variance_share_v3.csv")
    m = t.merge(pub, on="checkpoint", how="inner")
    print("\ncheck vs published 9-step subsampled share (uq_variance_share_v3.csv):")
    for _, r in m.iterrows():
        diff = r.eta2_all_frames - r.share_v3
        print(f"  {r.checkpoint:24s} all-frames {r.eta2_all_frames:.3f}  subsampled {r.share_v3:.3f}  diff {diff:+.3f}")
except FileNotFoundError:
    print("uq_variance_share_v3.csv not found, skip check")
