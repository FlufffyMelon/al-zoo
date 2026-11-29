"""Additional file 2 of the manuscript: metrics of all evaluated checkpoints (v3 rules).

One row per (run, evaluated checkpoint at 0, 1000, ..., 5000 DFT calculation attempts):
pct_success (successes / 1999; optimizations without a DFT result count as failures), the five
outcome shares of Table 5, the energy and force MAE on D_test (starting conformations) and on
D_opt (DFT reference minima), and the computational cost of selection summed over the cycles.

Output: paper/derived/additional_file2_metrics.csv.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "paper_data" / "al_paper_data_20261021"
DER = ROOT / "derived"
OUT = DER / "additional_file2_metrics.csv"

m = pd.read_csv(DER / "metrics_by_run.csv")
start = pd.read_csv(DER / "valid_start_mae_by_run.csv")[["run_key", "n_confs", "e_mae_kcalmol", "f_mae_kcalmol_per_A"]]
dopt = pd.read_csv(DER / "d_opt_mae_by_run.csv")[["run_key", "n_confs", "e_mae_kcalmol", "f_mae_kcalmol_per_A"]]
cost = pd.read_csv(DATA / "run_cost_summary.csv")
cost["cost_gpu_h"] = (cost.calibration_h + cost.llpr_recompute_h + cost.rollout_h) * cost.n_gpus

HA2KCAL = 627.509474  # the manuscript reports energies in Hartree and forces in Hartree/A
for df in (start, dopt):
    df["e_mae_kcalmol"] /= HA2KCAL
    df["f_mae_kcalmol_per_A"] /= HA2KCAL
t = (m[["run_key", "n_confs", "success_pct", "lower_pct", "success_abs_pct",
        "near_miss_pct", "miss_gt3_pct", "no_dft_pct"]]
     .merge(start, on=["run_key", "n_confs"], how="left")
     .merge(dopt, on=["run_key", "n_confs"], how="left", suffixes=("_d_test", "_d_opt"))
     .merge(cost[["run_key", "cost_gpu_h"]], on="run_key", how="left"))
t = t.rename(columns={
    "n_confs": "dft_calculation_attempts",
    "success_pct": "pct_success",
    "lower_pct": "lower_conformer_pct",
    "success_abs_pct": "same_pct",
    "near_miss_pct": "near_miss_pct",
    "miss_gt3_pct": "miss_pct",
    "no_dft_pct": "no_dft_result_pct",
    "e_mae_kcalmol_d_test": "e_mae_d_test_hartree",
    "f_mae_kcalmol_per_A_d_test": "f_mae_d_test_hartree_per_A",
    "e_mae_kcalmol_d_opt": "e_mae_d_opt_hartree",
    "f_mae_kcalmol_per_A_d_opt": "f_mae_d_opt_hartree_per_A",
})
t = t[t.dft_calculation_attempts.isin([0, 1000, 2000, 3000, 4000, 5000])]
t = t.sort_values(["run_key", "dft_calculation_attempts"])
t.to_csv(OUT, index=False)
print(t.head(12).round(3).to_string())
print("saved", OUT, "rows:", len(t))
