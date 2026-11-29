"""Derived data for the tables and figures that use test-set MAE and replay-buffer statistics.

mae_by_run.csv: energy and force MAE on the 2000-conformation test set (test_trajectories_initial) for every run and
checkpoint at the end of every AL cycle (N = 0, 500, 1000, ..., 5000 added conformations).
  N = 0: the baseline checkpoint, recomputed by tools/ckpt_mae.py (baseline_accuracy.csv, rows "computed ...").
  N > 0: trainer.eval on test_trajectories_initial at the end of AL cycle N / 500 (al_iterations.csv), i.e. the same
         checkpoint that is evaluated by the optimisations. Force MAE is over all 3N force components.
buffer_stats.csv: per run, conformations in the replay buffer, distinct molecules (moses_id), share of the buffer that
comes from molecules selected more than once, number of molecules selected in >= 3 different cycles, max selections of
one molecule.
final_geom_mae_by_run.csv: energy and force MAE of the model at the final geometry of its own optimisation of each of
the 2000 test conformations, against the DFT single point at that geometry, per run and evaluated checkpoint
(N = 0, 1000, ..., 5000), same definition as trainer.eval (force MAE pooled over all 3N components of all molecules).
Computed on the GPU server (final_geom_mae/, see its README.md); optimisations without a DFT result are excluded.
(The eval's own final_force_mse compares the model force at the step before the final geometry with the DFT force at
the final geometry, so it is not used.)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT / "paper" / "derived"
HA = 627.509474

BASE = {"golf_openff": "baseline_plain", "llpr_energy": "baseline_plain", "random_plain": "baseline_plain",
        "mve": "baseline_mve", "random_mve": "baseline_mve", "random_uniform_mve": "baseline_mve",
        "random_late_mve": "baseline_mve", "mve_dedup": "baseline_mve",
        "de": "baseline_de", "random_de": "baseline_de",
        "ens_heads": "baseline_ens_heads", "random_ens_heads": "baseline_ens_heads"}

acc = pd.read_csv(DATA / "baseline_accuracy.csv")
acc = acc[(acc.split == "test_trajectories_initial") & acc.source.str.startswith("computed")].set_index("model")
it = pd.read_csv(DATA / "al_iterations.csv")

rows = []
for run_key, base in BASE.items():
    rows.append(dict(run_key=run_key, n_confs=0, e_mae_kcalmol=acc.loc[base, "e_mae_kcalmol"],
                     f_mae_kcalmol_per_A=acc.loc[base, "f_mae_kcalmol_per_A"]))
    d = it[it.run_key == run_key]                    # every cycle (500, 1000, ..., 5000)
    for _, r in d.iterrows():
        rows.append(dict(run_key=run_key, n_confs=int(r.cycle * 500),
                         e_mae_kcalmol=r.eval_energy_mae_ha_end_of_cycle * HA,
                         f_mae_kcalmol_per_A=r.eval_force_mae_ha_per_A_end_of_cycle * HA))
mae = pd.DataFrame(rows).sort_values(["run_key", "n_confs"])
OUT.mkdir(parents=True, exist_ok=True)
mae.to_csv(OUT / "mae_by_run.csv", index=False)

buf = pd.read_csv(DATA / "replay_buffers.csv")
rows = []
for run_key, d in buf[buf.run_key.isin(BASE)].groupby("run_key"):
    n = d.groupby("moses_id").size()
    cyc = d.groupby("moses_id").cycle.nunique()
    rows.append(dict(run_key=run_key, n_buffer=len(d), n_molecules=d.moses_id.nunique(),
                     share_repeated=n[n > 1].sum() / len(d), n_mol_3plus_cycles=int((cyc >= 3).sum()),
                     max_per_molecule=int(n.max())))
pd.DataFrame(rows).to_csv(OUT / "buffer_stats.csv", index=False)
print(mae.pivot(index="run_key", columns="n_confs", values="f_mae_kcalmol_per_A").round(3))
print(pd.DataFrame(rows).round(3).to_string())

fg = pd.read_csv(DATA / "final_geom_mae" / "final_geom_mae_summary.csv")
fg = fg[fg.run_key.isin(BASE)][["run_key", "n_confs", "n_used", "e_mae_kcalmol", "f_mae_kcalmol_per_A"]]
fg.to_csv(OUT / "final_geom_mae_by_run.csv", index=False)
print(fg.pivot(index="run_key", columns="n_confs", values="f_mae_kcalmol_per_A").round(3))
