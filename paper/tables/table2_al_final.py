"""Table S2: models after active learning (5000 DFT calculation attempts), five approaches.

All metrics follow Table 1 of the main text (v3 definitions):
- MAE on D_test: energy / force MAE on the 1999 starting conformations (paper/derived/valid_start_mae_by_run.csv).
- MAE on D_opt: energy / force MAE at the last conformations of the DFT optimization trajectories, the DFT
  reference minima (paper/derived/d_opt_mae_by_run.csv).
- pct_success and Delta pct_success (vs the same model before AL, N = 0) from paper/derived/metrics_by_run.csv:
  successes / 1999, optimizations without a DFT result count as unsuccessful.
- Selection cost = GPU-hours spent choosing conformations for DFT: threshold calibration + NNP optimization rollouts
  during collection (+ LLPR covariance recompute), summed over 10 AL cycles, times the number of GPUs
  (run_cost_summary.csv). DFT and fine-tuning are excluded: every run makes 5000 DFT calls and the same training epochs.
Each method runs on its own baseline (MVE, DE, ensemble of heads); LLPR and GOLF run on the plain DimeNet++ baseline.
Composition of the selected conformations (distinct molecules, repeats) is in Table S3 (tables/table_acquired.py).
Writes LaTeX (Springer sn-jnl) and a CSV.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT.parent / "AL_for_optim_bench" / "tables" / "table2_al_final"

RUNS = [  # baseline model, acquisition label, run_key
    ("DimeNet++",         "GOLF",       "golf_openff"),
    ("DimeNet++",         "LLPR",              "llpr_energy"),
    ("MVE",               "MVE",               "mve"),
    ("DE",                "DE",                "de"),
    ("Ensemble of heads", r"\begin{tabular}[t]{@{}l@{}}Ensemble\\of heads\end{tabular}", "ens_heads"),
]
N_FINAL = 5000

summ = pd.read_csv(ROOT / "paper" / "derived" / "metrics_by_run.csv").set_index(["run_key", "n_confs"])
mae = pd.read_csv(ROOT / "paper" / "derived" / "valid_start_mae_by_run.csv").set_index(["run_key", "n_confs"])
fin = pd.read_csv(ROOT / "paper" / "derived" / "d_opt_mae_by_run.csv").set_index(["run_key", "n_confs"])
cost = pd.read_csv(DATA / "run_cost_summary.csv").set_index("run_key")

HA2KCAL = 627.509474  # energies and forces are reported in 10^-3 Hartree and 10^-3 Hartree/A

baseline_run = {"DimeNet++": "llpr_energy", "MVE": "mve", "DE": "de", "Ensemble of heads": "ens_heads"}
rows = []
for base, acq, run_key in RUNS:
    c = cost.loc[run_key]
    k = (run_key, N_FINAL)
    rows.append(dict(
        base=base, acquisition=acq, run_key=run_key,
        e_init=1e3 * mae.loc[k, "e_mae_kcalmol"] / HA2KCAL, f_init=1e3 * mae.loc[k, "f_mae_kcalmol_per_A"] / HA2KCAL,
        e_final=1e3 * fin.loc[k, "e_mae_kcalmol"] / HA2KCAL, f_final=1e3 * fin.loc[k, "f_mae_kcalmol_per_A"] / HA2KCAL,
        success=summ.loc[k, "success_pct"], d_success=summ.loc[k, "success_pct"] - summ.loc[(baseline_run[base], 0), "success_pct"],
        cost_gpu_h=(c.calibration_h + c.llpr_recompute_h + c.rollout_h) * c.n_gpus,
    ))
t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT.with_suffix(".csv"), index=False)
print(t.drop(columns=["acquisition"]).round(3).to_string())

best = {c: (t[c].idxmin() if c != "success" else t[c].idxmax())
        for c in ["e_init", "f_init", "e_final", "f_final", "success"]}


def cell(i, c, nd):
    s = f"{t.loc[i, c]:.{nd}f}"
    return rf"\textbf{{{s}}}" if best.get(c) == i else s


lines = [
    r"\begin{table}[h]",
    r"\caption{Models after active learning with 5000 DFT calculation attempts. The MAE columns follow "
    r"Table~1 of the main text: $\mathcal{D}_{\mathrm{test}}$ on the starting conformations of the test set, "
    r"$\mathcal{D}_{\mathrm{opt}}$ at the DFT reference minima, in $10^{-3}$\,Hartree and $10^{-3}$\,Hartree/\AA; "
    r"$\mathrm{pct}_{\mathrm{success}}$ (in \%) is the share of the 1999 test conformations optimized successfully. "
    r"Each method is applied to its own pretrained model (MVE, DE and the ensemble of heads), while LLPR and GOLF "
    r"are applied to pretrained DimeNet++. $\Delta\mathrm{pct}_{\mathrm{success}}$ is the change relative to the same "
    r"pretrained model (Table~1 of the main text), in percentage points. The computational cost of selection is the "
    r"GPU time spent on the selection of conformations for DFT calculations (threshold calibration, recomputation of "
    r"the LLPR covariance and NNP optimizations during selection), summed over all cycles. DFT calculations and "
    r"fine-tuning are outside this measure. The composition of the selected set is given in Table~\ref{tab:acquired}. "
    r"Best values are in bold.}\label{tab:al_final}%",
    r"\setlength{\tabcolsep}{4.5pt}",
    r"\begin{tabular}{@{}lccccccc@{}}",
    r"\toprule",
    r"\multirow{2}{*}{Method} & \multicolumn{2}{c}{$\mathcal{D}_{\mathrm{test}}$} & \multicolumn{2}{c}{$\mathcal{D}_{\mathrm{opt}}$} & "
    r"\multirow{2}{*}{$\mathrm{pct}_{\mathrm{success}}$} & \multirow{2}{*}{$\Delta\mathrm{pct}_{\mathrm{success}}$} & "
    r"\begin{tabular}[b]{@{}c@{}}Cost of\\selection,\end{tabular} \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
    r" & MAE$_E$ & MAE$_F$ & MAE$_E$ & MAE$_F$ & & & GPU-h \\",
    r"\midrule",
]
for i, r in t.iterrows():
    lines.append(" & ".join([r.acquisition, cell(i, "e_init", 2), cell(i, "f_init", 3), cell(i, "e_final", 2),
                             cell(i, "f_final", 3), cell(i, "success", 1), f"{r.d_success:+.1f}",
                             f"{r.cost_gpu_h:.1f}"]) + r" \\")
lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]
OUT.with_suffix(".tex").write_text("\n".join(lines) + "\n")
print("saved", OUT.with_suffix(".tex"))
