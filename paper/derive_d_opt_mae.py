"""MAE of every evaluated checkpoint on D_opt, the last conformations of the DFT reference trajectories.

v3 rule: the DFT optimization trajectory of conformation 1145 is excluded from all datasets, so
D_opt has 1999 conformations (Additional file 1, Section S1). Data: per-frame errors of all 49
checkpoints in error_metrics/dft_traj_errors.parquet (no new inference; the frame errors are
independent of the filter).

Force MAE is pooled over all Cartesian components of all atoms of all conformations, as in
trainer.eval: sum(|dF|) / (3 * sum n_atoms) = atom-weighted mean of the per-frame F_mae_HaA.
Energy MAE is the mean of |E_pred - E_DFT| over the conformations.

Output: paper/derived/d_opt_mae_by_run.csv, one row per (run_key, n_confs). Checkpoints shared by
several runs (N = 0 of the plain family) are exploded into one row per run_key, as in
derive_valid_start_mae.py.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "paper_data" / "al_paper_data_20261021"
OUT = ROOT / "derived" / "d_opt_mae_by_run.csv"

EXCLUDED_CONFORMATION = 1145  # invalid DFT label; the whole trajectory leaves all datasets (S1)
HA2KCAL = 627.509474

df = pd.read_parquet(DATA / "error_metrics" / "dft_traj_errors.parquet",
                     columns=["checkpoint", "run_key", "n_confs", "conformation_id", "rel_step",
                              "n_atoms", "err_E_abs_kcalmol", "F_mae_HaA"])
last = df[(df.rel_step == 1.0) & (df.conformation_id != EXCLUDED_CONFORMATION)]
assert last.groupby("checkpoint").size().eq(1999).all()

rows = []
for (ck, rk, n), g in last.groupby(["checkpoint", "run_key", "n_confs"]):
    for run_key in rk.split(";"):
        rows.append(dict(
            run_key=run_key, n_confs=int(n), n_used=len(g),
            e_mae_kcalmol=g.err_E_abs_kcalmol.mean(),
            f_mae_kcalmol_per_A=(g.F_mae_HaA * g.n_atoms).sum() / g.n_atoms.sum() * HA2KCAL,
        ))
t = pd.DataFrame(rows).sort_values(["run_key", "n_confs"])
assert not t.duplicated(["run_key", "n_confs"]).any()
t.to_csv(OUT, index=False)

pivot = t.pivot(index="run_key", columns="n_confs", values="f_mae_kcalmol_per_A") / HA2KCAL * 1e3
print("force MAE on D_opt, 1e-3 Hartree/A:")
print(pivot.round(3).to_string())
print("saved", OUT)
