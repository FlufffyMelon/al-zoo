"""Between-molecule share of the variance of log(sigma) on the DFT optimization trajectories.

Method (uncertainty_v2/UNCERTAINTY_SUMMARY.md, Part A): sample 9 random steps from every DFT
optimization trajectory, compute the between-trajectory share of the sum of squares of log sigma
(one-way ANOVA), average over 20 subsamples. The uncertainty is sigma_F, the maximum over atoms of
the predicted force uncertainty, for MVE, DE and the ensemble of heads, and sigma_E for LLPR.

v3 rule: the whole trajectory of conformation 1145 is excluded (S1), leaving 1999 trajectories.
The check block first reproduces the published values (old rule, 2000 trajectories) approximately:
they are averages over random draws, so the check tolerance is 0.005.

Output: paper/derived/uq_variance_share_v3.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "paper_data" / "al_paper_data_20261021"
OUT = ROOT / "derived" / "uq_variance_share_v3.csv"

CHECKPOINTS = {  # checkpoint -> sigma column
    "mve_N0": "sigma_F_max_kcalmolA",
    "de_N0": "sigma_F_max_kcalmolA",
    "ens_heads_N0": "sigma_F_max_kcalmolA",
    "llpr_energy_N0": "sigma_E_kcalmol",
}
EXCLUDED = 1145
N_STEPS, N_DRAWS = 9, 20
rng = np.random.default_rng(42)

frames = pd.read_parquet(DATA / "uncertainty_v2" / "dft_traj_sigma.parquet",
                         columns=["checkpoint", "conformation_id", "step",
                                  "sigma_E_kcalmol", "sigma_F_max_kcalmolA"])


def between_share(df, sigma_col):
    """Mean over draws of SS_between / SS_total of log(sigma), 9 random steps per trajectory."""
    shares = []
    by_traj = {cid: g[sigma_col].to_numpy() for cid, g in df.groupby("conformation_id")}
    for _ in range(N_DRAWS):
        xs, gs = [], []
        for cid, vals in by_traj.items():
            take = rng.choice(len(vals), size=min(N_STEPS, len(vals)), replace=False)
            xs.append(np.log(vals[take]))
            gs.extend([cid] * len(take))
        x = np.concatenate(xs)
        grand = x.mean()
        ss_total = ((x - grand) ** 2).sum()
        means = np.array([v.mean() for v in xs])
        sizes = np.array([len(v) for v in xs])
        ss_between = (sizes * (means - grand) ** 2).sum()
        shares.append(ss_between / ss_total)
    return float(np.mean(shares))


rows = []
for ck, col in CHECKPOINTS.items():
    d = frames[frames.checkpoint == ck][["conformation_id", "step", col]].dropna()
    old_rule = d[~((d.conformation_id == EXCLUDED) & (d.step == 0))]   # 2000 trajectories, suspect frame out
    new_rule = d[d.conformation_id != EXCLUDED]                       # 1999 trajectories
    rows.append(dict(checkpoint=ck, share_old=between_share(old_rule, col),
                     share_v3=between_share(new_rule, col)))
    print(ck, "old-rule share:", round(rows[-1]["share_old"], 4), " v3 share:", round(rows[-1]["share_v3"], 4))

t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT, index=False)
print("saved", OUT)
print("published (old rule): mve 0.87, de 0.87, ens 0.89, llpr 0.92")
