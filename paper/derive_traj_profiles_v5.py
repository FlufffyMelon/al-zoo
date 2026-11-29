"""Profiles of the force error along the DFT optimization trajectories, extended set of checkpoints (SI).

Same rule as paper/derive_traj_profiles.py (v3): the whole DFT optimization trajectory of conformation 1145 is
excluded (Additional file 1, Section S1), 1999 trajectories remain; FIVE intervals of the normalized step
t/(L-1) with the edges np.linspace(0, 1, 6), bin k is [edges[k-1], edges[k]) and the last interval also holds
t/(L-1) = 1; a conformation with m frames in an interval gets the weight 1/m per frame (traj_equal weighting
of error_metrics Part A). Because the ten intervals of v4 are merged pairwise into five, m is recomputed on
the merged intervals: it counts the frames of the conformation inside the wider interval. Data: per-frame
errors in error_metrics/dft_traj_errors.parquet; no new inference.

Same checkpoints and columns as v4 (paper/derive_traj_profiles_v4.py), including
  F_med_HaA  -- the weighted median of the per-frame F_mae_HaA (the mean |dF| over the 3N force components of
                the frame), each frame inheriting the weight 1/m of its conformation.
There is no reference profile for five intervals, so instead of the v3 cross-check of v4 the script asserts
that every checkpoint has exactly five bins and all profile values are finite.

Output: paper/derived/traj_profiles_v5.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "paper_data" / "al_paper_data_20261021"
OUT = ROOT / "derived" / "traj_profiles_v5.csv"

# Fig. 5 (MVE family) + the SI families: DimeNet++ (plain), DE, ensemble of heads.
CHECKPOINTS = ["mve_N0", "mve_N5000", "random_mve_N5000",
               "plain_N0", "golf_openff_N5000", "llpr_energy_N5000", "random_plain_N5000",
               "de_N0", "de_N5000", "random_de_N5000",
               "ens_heads_N0", "ens_heads_N5000", "random_ens_heads_N5000"]
EXCLUDED = 1145  # conformation whose whole trajectory leaves all datasets (S1)
S_EDGES = np.linspace(0, 1, 6)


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
# No v3-style cross-check exists for five intervals: assert the shape and the finiteness instead.
assert (new.groupby("checkpoint").size() == 5).all(), "every checkpoint must have five bins"
value_cols = ["F_mae_HaA", "F_med_HaA", "F_cos_median", "E_mae_kcalmol"]
assert np.isfinite(new[value_cols].to_numpy()).all(), "all profile values must be finite"

OUT.parent.mkdir(parents=True, exist_ok=True)
new.to_csv(OUT, index=False)

print("\nv5 profiles (1999 trajectories, five intervals): F_med x 1e3 Ha/A and F_cos_median")
for ck in CHECKPOINTS:
    d = new[new.checkpoint == ck]
    print(f"{ck:22s} F_med:", " ".join(f"{v * 1e3:5.2f}" for v in d.F_med_HaA),
          " cos:", " ".join(f"{v:5.2f}" for v in d.F_cos_median))
print("saved", OUT)
