"""Profiles of the force error along the DFT optimization trajectories for Fig. 5 of the main text.

v3 rule: the DFT optimization trajectory of conformation 1145 is excluded from D_traj (Additional
file 1, Section S1), so the profiles cover 1999 trajectories. Data: per-frame errors in
error_metrics/dft_traj_errors.parquet; no new inference is needed.

The binning and the aggregation replicate error_metrics Part A (paper_data/.../tools/em_partA.py)
exactly: ten intervals of the normalized step t/(L-1) with the edges np.linspace(0, 1, 11), bin k is
[edges[k-1], edges[k]) and the last interval also holds t/(L-1) = 1; a conformation whose trajectory
contributes m conformations to an interval gets the weight 1/m; the force MAE is the atom-weighted
mean (sum(w * F_mae * 3n) / sum(w * 3n)); the cosine similarity median is the weighted median.

The script first reproduces error_metrics/profiles.csv (old rule: only frame 0 of trajectory 1145
excluded) as a check, then computes the v3 profiles and writes paper/derived/traj_profiles_v3.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "paper_data" / "al_paper_data_20261021"
OUT = ROOT / "derived" / "traj_profiles_v3.csv"

CHECKPOINTS = ["mve_N0", "mve_N5000", "random_mve_N5000"]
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
            F_cos_median=weighted_median(g.F_cos.to_numpy(), w),
            E_mae_kcalmol=np.sum(g.err_E_abs_kcalmol.to_numpy() * w) / np.sum(w),
        ))
    return pd.DataFrame(rows).sort_values(["checkpoint", "bin"])


old = pd.read_parquet(DATA / "error_metrics" / "dft_traj_errors.parquet",
                      columns=["checkpoint", "conformation_id", "step", "n_steps_traj",
                               "n_atoms", "F_mae_HaA", "F_cos", "err_E_abs_kcalmol"])
# The parquet stores float32; Part A binned the float64 rel_step = step / (n_steps_traj - 1),
# which we recover exactly from the integer columns.
old["rel_step"] = old.step / (old.n_steps_traj - 1)

# --- check: reproduce profiles.csv (old rule: exclude only frame 0 of trajectory 1145) ---
ref = pd.read_csv(DATA / "error_metrics" / "profiles.csv")
ref = ref[(ref.axis == "rel_step") & (ref.weighting == "traj_equal") & ref.checkpoint.isin(CHECKPOINTS)]
mine = profiles(old[~((old.conformation_id == EXCLUDED) & (old.step == 0))])
merged = mine.merge(ref, on=["checkpoint", "bin"], suffixes=("_mine", "_ref"))
for col in ["n_frames", "n_trajectories", "F_mae_HaA", "F_cos_median", "E_mae_kcalmol"]:
    print(f"check {col}: max |diff| = {(merged[f'{col}_mine'] - merged[f'{col}_ref']).abs().max():.3e}")
assert (merged.n_frames_mine == merged.n_frames_ref).all()

# --- v3 profiles: the whole trajectory of 1145 leaves D_traj ---
new = profiles(old[old.conformation_id != EXCLUDED])
OUT.parent.mkdir(parents=True, exist_ok=True)
new.to_csv(OUT, index=False)
print("\nv3 profiles (1999 trajectories), F_mae x 1e3 Ha/A and F_cos_median:")
for ck in CHECKPOINTS:
    d = new[new.checkpoint == ck]
    print(ck, "F_mae:", " ".join(f"{v*1e3:5.2f}" for v in d.F_mae_HaA))
    print(ck, "cos  :", " ".join(f"{v:5.2f}" for v in d.F_cos_median))
print("saved", OUT)
