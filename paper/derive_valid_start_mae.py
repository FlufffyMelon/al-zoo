"""Prepare starting-conformation MAE for the manuscript using valid DFT labels."""
from pathlib import Path

import pandas as pd

PAPER = Path(__file__).resolve().parent
DATA = PAPER.parent / "paper_data" / "al_paper_data_20261021" / "error_metrics"
HA2KCAL = 627.509474

summary = pd.read_csv(DATA / "traj_error_summary.csv")
start = summary.loc[summary.subset.eq("frame0") & summary.weighting.eq("pooled")].copy()
assert len(start) == 49 and start.n_frames.eq(1999).all()
plain = start.loc[start.checkpoint.eq("plain_N0")]
assert len(plain) == 1
start = pd.concat([start.loc[~start.checkpoint.eq("plain_N0")],
                   *(plain.assign(run_key=run) for run in ("golf_openff", "llpr_energy", "random_plain"))])
start = start.assign(run_key=start.run_key.str.split(";")).explode("run_key")
start["f_mae_kcalmol_per_A"] = start.F_mae_HaA * HA2KCAL
start = start.rename(columns={"E_mae_kcalmol": "e_mae_kcalmol", "n_frames": "n_used"})
start = start[["run_key", "n_confs", "n_used", "e_mae_kcalmol", "f_mae_kcalmol_per_A"]]
# If available, add the archived runs' odd-cycle checkpoints from the same inference protocol.
extra = DATA / "start_mae_odd_cycles.csv"
if extra.is_file():
    odd = pd.read_csv(extra)
    assert odd.n_used.eq(1999).all() and odd.n_confs.mod(1000).eq(500).all()
    start = pd.concat([start, odd[start.columns]])
assert not start.duplicated(["run_key", "n_confs"]).any()
start.sort_values(["run_key", "n_confs"]).to_csv(PAPER / "derived" / "valid_start_mae_by_run.csv", index=False)
