"""Profiles of the force error along the DFT optimization trajectories, extended set of checkpoints (SI).

Same rule as paper/derive_traj_profiles.py (v3): the whole DFT optimization trajectory of conformation 1145 is
excluded (Additional file 1, Section S1), 1999 trajectories remain; ten intervals of the normalized step t/(L-1)
with the edges np.linspace(0, 1, 11), bin k is [edges[k-1], edges[k]) and the last interval also holds t/(L-1) = 1;
a conformation with m frames in an interval gets the weight 1/m per frame (traj_equal weighting of
error_metrics Part A). Data: per-frame errors in error_metrics/dft_traj_errors.parquet; no new inference.

Difference to v3: all checkpoints needed by Fig. 5 and the SI trajectory figures, and one extra column
  F_med_HaA  -- the weighted median of the per-frame F_mae_HaA (the mean |dF| over the 3N force components of the
                frame), each frame inheriting the weight 1/m of its conformation. This is the robust analogue of the
                MAE for the force-error profiles: a single conformation cannot move the median.
Note: the per-component |dF_ia| values requested for a component-level weighted median are not stored anywhere
(em_dump.py writes per-frame sums only), so the per-frame mean over the 3N components is the finest available
quantity; F_med_HaA is its weighted median (documented in paper/derived/round4_figures_notes.md).

Output: paper/derived/traj_profiles_v4.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "paper_data" / "al_paper_data_20261021"
OUT = ROOT / "derived" / "traj_profiles_v4.csv"

# Fig. 5 (MVE family) + the SI families: DimeNet++ (plain), DE, ensemble of heads.
CHECKPOINTS = ["mve_N0", "mve_N5000", "random_mve_N5000",
               "plain_N0", "golf_openff_N5000", "llpr_energy_N5000", "random_plain_N5000",
               "de_N0", "de_N5000", "random_de_N5000",
               "ens_heads_N0", "ens_heads_N5000", "random_ens_heads_N5000"]
EXCLUDED = 1145  # conformation whose whole trajectory leaves all datasets (S1)
S_EDGES = np.linspace(0, 1, 11)


def weighted_median(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


def bin_index(x, edges):
    i = np.searchsorted(edges, x, side="right")
    i[x == edges[-1]] = len(edges) - 1
    return i


def profiles(df):
    df = df[df.checkpoint.isin(CHECKPOINTS)].copy()
    df["bin"] = bin_index(df.rel_step.to_numpy(), S_EDGES)
    rows = []
    for (ck, b), g in df.groupby(["checkpoint", "bin"]):
        cnt = g.groupby("conformation_id").conformation_id.transform("size").to_numpy()
        w = 1.0 / cnt
        n3 = 3 * g.n_atoms.to_numpy()
        rows.append(dict(
            checkpoint=ck, bin=int(b), bin_lo=S_EDGES[b - 1], bin_hi=S_EDGES[b],
            n_frames=len(g), n_trajectories=g.conformation_id.nunique(),
            F_mae_HaA=np.sum(g.F_mae_HaA.to_numpy() * n3 * w) / np.sum(n3 * w),
            F_med_HaA=weighted_median(g.F_mae_HaA.to_numpy(), w),
            F_cos_median=weighted_median(g.F_cos.to_numpy(), w),
            E_mae_kcalmol=np.sum(g.err_E_abs_kcalmol.to_numpy() * w) / np.sum(w),
        ))
    return pd.DataFrame(rows).sort_values(["checkpoint", "bin"]).reset_index(drop=True)


old = pd.read_parquet(DATA / "error_metrics" / "dft_traj_errors.parquet",
                      columns=["checkpoint", "conformation_id", "step", "n_steps_traj", "n_atoms",
                               "F_mae_HaA", "F_cos", "err_E_abs_kcalmol"])
# The parquet stores float32; Part A binned the float64 rel_step = step / (n_steps_traj - 1),
# which we recover exactly from the integer columns.
old["rel_step"] = old.step / (old.n_steps_traj - 1)

new = profiles(old[old.conformation_id != EXCLUDED])
OUT.parent.mkdir(parents=True, exist_ok=True)
new.to_csv(OUT, index=False)

# --- check: the three mve-family checkpoints must reproduce traj_profiles_v3.csv exactly ---
v3 = pd.read_csv(ROOT / "derived" / "traj_profiles_v3.csv")
m = new[new.checkpoint.isin(v3.checkpoint.unique())].merge(
    v3, on=["checkpoint", "bin"], suffixes=("_v4", "_v3"))
for col in ["n_frames", "n_trajectories", "F_mae_HaA", "F_cos_median", "E_mae_kcalmol"]:
    diff = (m[f"{col}_v4"] - m[f"{col}_v3"]).abs().max()
    print(f"check {col}: max |v4 - v3| = {diff:.3e}")
    assert diff < 1e-9, col
assert (new.groupby("checkpoint").size() == 10).all(), "every checkpoint must have ten bins"

print("\nv4 profiles (1999 trajectories): F_med x 1e3 Ha/A (median force error) and F_cos_median")
for ck in CHECKPOINTS:
    d = new[new.checkpoint == ck]
    print(f"{ck:22s} F_med:", " ".join(f"{v * 1e3:5.2f}" for v in d.F_med_HaA),
          " cos:", " ".join(f"{v:5.2f}" for v in d.F_cos_median))
print("saved", OUT)
