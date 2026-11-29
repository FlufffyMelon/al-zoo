"""Round 4, task 1: Spearman rho between the matched uncertainty and error on D_opt.

D_opt = the last conformations of the 1999 DFT optimisation trajectories (the DFT reference minima,
max atomic DFT force < 2 kcal/(mol A) there), one value per checkpoint. The uncertainty/error pairs
follow Table 4 (paper/tables/table4_uncertainty.py): max-over-atoms sigma_F vs max-over-atoms force
error for MVE, DE and the ensemble of heads; sigma_E vs |E_pred - E_DFT| for LLPR.

v3 rule: the whole trajectory of conformation 1145 is excluded (Additional file 1, S1), leaving 1999
trajectories. The script also recomputes the published D_test (starting conformations) and D_traj
(within-trajectory median) columns as a check.

Data: paper_data/al_paper_data_20261021/uncertainty_v2/dft_traj_sigma.parquet (needs pyarrow).
Output: paper/derived/round4_dopt_correlation.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]   # paper/
DATA = ROOT.parent / "paper_data" / "al_paper_data_20261021"
UNC = DATA / "uncertainty_v2" / "dft_traj_sigma.parquet"
OUT = ROOT / "derived" / "round4_dopt_correlation.csv"

EXCLUDED = 1145  # conformation whose whole trajectory leaves all datasets (S1)

# label, checkpoints (pretrained, AL, RS)
METHODS = [
    ("LLPR",              ("llpr_energy_N0", "llpr_energy_N5000_refit", "random_plain_N5000")),
    ("MVE",               ("mve_N0", "mve_N5000", "random_mve_N5000")),
    ("DE",                ("de_N0", "de_N5000", "random_de_N5000")),
    ("Ensemble of heads", ("ens_heads_N0", "ens_heads_N5000", "random_ens_heads_N5000")),
]
STATES = ["pretrained", "al", "random"]

COLS = ["checkpoint", "conformation_id", "step", "n_steps_traj", "f_dft_max_atom_kcalmolA",
        "sigma_F_max_kcalmolA", "err_F_max_kcalmolA", "sigma_E_kcalmol", "err_E_kcalmol"]

frames = pd.read_parquet(UNC, columns=COLS)
frames = frames.loc[frames.conformation_id.ne(EXCLUDED)]   # v3 rule: 1999 trajectories
pairs = {}
for label, cks in METHODS:
    for ck in cks:
        pairs[ck] = label == "LLPR"


def spearman(x, y):
    x, y = pd.Series(x), pd.Series(y)
    return float(x.rank().corr(y.rank()))


def within_traj_median(df, cols):
    """Spearman rho inside every trajectory, median over trajectories (same algebra as Table 4)."""
    group = df.conformation_id
    ranks = df.groupby(group)[list(cols)].rank()
    ranks -= ranks.groupby(group).transform("mean")
    cross = (ranks.iloc[:, 0] * ranks.iloc[:, 1]).groupby(group).sum()
    squares = ranks.pow(2).groupby(group).sum()
    rho = cross / np.sqrt(squares.iloc[:, 0] * squares.iloc[:, 1])
    return float(rho.median())


rows = []
for label, cks in METHODS:
    for state, ck in zip(STATES, cks):
        u_col = "sigma_E_kcalmol" if label == "LLPR" else "sigma_F_max_kcalmolA"
        e_col = "err_E_kcalmol" if label == "LLPR" else "err_F_max_kcalmolA"
        d = frames.loc[frames.checkpoint.eq(ck), ["conformation_id", "step", "n_steps_traj", u_col, e_col]].dropna()
        assert d.conformation_id.nunique() == 1999, (ck, d.conformation_id.nunique())
        start = d.loc[d.step.eq(0), [u_col, e_col]]
        last = d.loc[d.step.eq(d.n_steps_traj - 1), [u_col, e_col]]
        assert len(start) == 1999 and len(last) == 1999, (ck, len(start), len(last))
        row = dict(method=label, state=state, checkpoint=ck,
                   rho_dtest=spearman(start[u_col], start[e_col]),
                   rho_dtraj=within_traj_median(d, [u_col, e_col]),
                   rho_dopt=spearman(last[u_col], last[e_col]),
                   n_dopt=len(last))
        rows.append(row)
        print(f"{label:18s} {state:10s} {ck:24s} D_test {row['rho_dtest']:+.3f}  "
              f"D_traj {row['rho_dtraj']:+.3f}  D_opt {row['rho_dopt']:+.3f}")

t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT, index=False)
print("saved", OUT)

# sanity: the D_opt frames are converged DFT minima (max atomic DFT force)
lastf = frames.loc[frames.step.eq(frames.n_steps_traj - 1), "f_dft_max_atom_kcalmolA"]
print("\nD_opt max atomic DFT force, kcal/(mol A): "
      f"median {lastf.median():.3f}, p95 {lastf.quantile(0.95):.3f}, max {lastf.max():.3f}")

print("\ncheck against published Table 4 (round to 2 decimals):")
pub = {"mve_N0": (0.87, 0.32), "mve_N5000": (0.83, 0.15), "random_mve_N5000": (0.84, 0.23),
       "de_N0": (0.88, 0.34), "de_N5000": (0.84, 0.16), "random_de_N5000": (0.83, 0.22),
       "ens_heads_N0": (0.89, 0.29), "ens_heads_N5000": (0.87, 0.11), "random_ens_heads_N5000": (0.86, 0.20),
       "llpr_energy_N0": (0.01, 0.02), "llpr_energy_N5000_refit": (-0.01, 0.04), "random_plain_N5000": (0.01, 0.01)}
for r in rows:
    p = pub[r["checkpoint"]]
    ok = (round(r["rho_dtest"], 2) == p[0]) and (round(r["rho_dtraj"], 2) == p[1])
    print(f"  {r['checkpoint']:24s} published {p}  recomputed ({r['rho_dtest']:.2f}, {r['rho_dtraj']:.2f})  {'OK' if ok else 'MISMATCH'}")
