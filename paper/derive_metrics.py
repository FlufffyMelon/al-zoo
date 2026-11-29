"""Per-run metrics used by every table and figure of the paper (one place for the metric definitions).

Input: eval_per_conformation.csv (per optimisation DFT results) and failure_analysis/per_optimisation_outcomes.csv
(category of every optimisation: success, near_miss_1to3, miss_gt3, dft_failed_exploded, dft_failed_intact).

Definitions (v3, stated in the Methods text of the main paper, not in captions):
* The test set D_test is the 1999 starting conformations of the benchmark test set after filtering.
  Conformation 1145 and its whole DFT optimization trajectory are excluded from all datasets
  (Additional file 1, Section S1), so every metric below drops that optimisation.
* Every optimisation without a successful DFT result counts as unsuccessful and stays in the
  denominator of pct_success: explosions (the molecule falls apart, no DFT energy is possible)
  and failures of the DFT calculation on an intact geometry. The denominator is |D_test| = 1999.
* Tables split success into lower_pct (E_res < -1 kcal/mol, a conformer below the DFT reference
  minimum) and success_abs_pct (-1 <= E_res < 1 kcal/mol); success_pct (E_res < 1) is used
  everywhere else. The outcome table sums explosions and intact DFT failures into the column
  "No DFT result" (no_dft_pct); the fragmentation-only share stays in exploded_pct.
* pct_final (mean / median) and E_res are averaged over optimisations with a DFT answer.
Output: paper/derived/metrics_by_run.csv, one row per (run_key, n_confs).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT / "paper" / "derived" / "metrics_by_run.csv"

EXCLUDED_CONFORMATION = 1145  # invalid DFT label; removed from D_test together with its trajectory (S1)

ev = pd.read_csv(DATA / "eval_per_conformation.csv", low_memory=False,
                 usecols=["run_key", "n_confs", "conformation_id", "success", "pct_of_minimized_energy", "e_res_kcalmol"])
cat = pd.read_csv(DATA / "failure_analysis" / "per_optimisation_outcomes.csv",
                  usecols=["run_key", "n_confs", "conformation_id", "category"])
d = ev.merge(cat, on=["run_key", "n_confs", "conformation_id"], how="left", validate="one_to_one")
assert d.category.notna().all()
d = d[d.conformation_id != EXCLUDED_CONFORMATION]   # 1145 is not part of D_test

rows = []
for (run_key, n), g in d.groupby(["run_key", "n_confs"]):
    assert len(g) == 1999, (run_key, n, len(g))
    counts = g.category.value_counts()
    n_test = len(g)
    answered = g[g.category.isin(["success", "near_miss_1to3", "miss_gt3"])]
    rows.append(dict(
        run_key=run_key, n_confs=n, n_test=n_test,
        success_pct=counts.get("success", 0) / n_test * 100,
        # The outcome table splits success (E_res < 1) into a lower conformer (E_res < -1) and |E_res| < 1
        lower_pct=(answered.e_res_kcalmol < -1).sum() / n_test * 100,
        success_abs_pct=((answered.e_res_kcalmol >= -1) & (answered.e_res_kcalmol < 1)).sum() / n_test * 100,
        near_miss_pct=counts.get("near_miss_1to3", 0) / n_test * 100,
        miss_gt3_pct=counts.get("miss_gt3", 0) / n_test * 100,
        no_dft_pct=(counts.get("dft_failed_exploded", 0) + counts.get("dft_failed_intact", 0)) / n_test * 100,
        exploded_pct=counts.get("dft_failed_exploded", 0) / n_test * 100,
        intact_failed_pct=counts.get("dft_failed_intact", 0) / n_test * 100,
        pct_final_mean=answered.pct_of_minimized_energy.mean() * 100,
        pct_final_median=answered.pct_of_minimized_energy.median() * 100,
        e_res_median_kcalmol=answered.e_res_kcalmol.median(),
    ))
t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT, index=False)
print(t[t.n_confs.isin([0, 5000])].round(2).to_string())
print("saved", OUT)
