"""Table 1: the four baseline models right after training on nablaDFT train-large, before any active learning.

All metrics on the filtered test set (v3 definitions, paper/derive_metrics.py and paper/derive_d_opt_mae.py):
- MAE on D_test: energy / force MAE on the 1999 starting conformations (valid_start_mae_by_run.csv).
- MAE on D_opt: energy / force MAE at the last conformations of the DFT optimization trajectories, the DFT
  reference minima (d_opt_mae_by_run.csv).
- pct_success from paper/derived/metrics_by_run.csv: successes / 1999; optimizations without a DFT result
  count as unsuccessful.
- GPU-h: wall-clock x number of GPUs of the baseline training run(s) (baseline_training_runs.csv).
Losses, weights, batch and the other training details are in Table S1 (tables/tableS1_training.py).
Writes LaTeX (Springer sn-jnl: booktabs + \\botrule) and a CSV with the same numbers.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT.parent / "AL_for_optim_bench" / "tables" / "table1_baselines"

# label, run key for the baseline evaluation, W&B IDs of the training jobs
FAMILIES = [
    ("DimeNet++",         "llpr_energy", ["pi3k6u19"]),
    ("MVE",               "mve",         ["e8iyfq92"]),
    ("DE",                "de",          ["h5iqzzay", "80khzuf8"]),
    ("Ensemble of heads", "ens_heads",   ["2t72jyko"]),
]

acc = pd.read_csv(ROOT / "paper" / "derived" / "valid_start_mae_by_run.csv").set_index(["run_key", "n_confs"])
runs = pd.read_csv(DATA / "baseline_training_runs.csv")
metrics = pd.read_csv(ROOT / "paper" / "derived" / "metrics_by_run.csv").set_index(["run_key", "n_confs"])
fin = pd.read_csv(ROOT / "paper" / "derived" / "d_opt_mae_by_run.csv").set_index(["run_key", "n_confs"])

HA2KCAL = 627.509474  # energies and forces are reported in 10^-3 Hartree and 10^-3 Hartree/A

rows = []
for label, run_key, wandb_ids in FAMILIES:
    r = runs[runs.wandb_run.str.contains("|".join(wandb_ids))]
    assert len(r) == len(wandb_ids), (label, len(r))
    rows.append(dict(
        model=label,
        e_init=1e3 * acc.loc[(run_key, 0), "e_mae_kcalmol"] / HA2KCAL, f_init=1e3 * acc.loc[(run_key, 0), "f_mae_kcalmol_per_A"] / HA2KCAL,
        e_final=1e3 * fin.loc[(run_key, 0), "e_mae_kcalmol"] / HA2KCAL, f_final=1e3 * fin.loc[(run_key, 0), "f_mae_kcalmol_per_A"] / HA2KCAL,
        success=metrics.loc[(run_key, 0), "success_pct"], gpu_hours=float((r.wall_h * r.n_gpus).sum()),
    ))
t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT.with_suffix(".csv"), index=False)
print(t.round(3).to_string())

best = {c: (t[c].idxmin() if c != "success" else t[c].idxmax())
        for c in ["e_init", "f_init", "e_final", "f_final", "success"]}


def cell(i, c, nd):
    s = f"{t.loc[i, c]:.{nd}f}"
    return rf"\textbf{{{s}}}" if best.get(c) == i else s


lines = [
    r"\begin{table}[h]",
    r"\caption{Pretrained models before active learning. The models are trained on $\nabla^2$DFT train-large. All four "
    r"models share the DimeNet++ architecture: DimeNet++ is the standard model, MVE, DE and the ensemble of heads add "
    r"uncertainty outputs; their losses and training details are given in Table~S1 in Additional file~1. "
    r"$\mathcal{D}_{\mathrm{test}}$: MAE of energy ($10^{-3}$\,Hartree) and forces ($10^{-3}$\,Hartree/\AA) on the "
    r"starting conformations of the test set. $\mathcal{D}_{\mathrm{opt}}$: MAE at the last conformations of the DFT "
    r"optimization trajectories, the DFT reference minima. $\mathrm{pct}_{\mathrm{success}}$ (in \%) is the share of "
    r"the 1999 test conformations optimized successfully by L-BFGS with the NNP (200 steps). GPU-h is the training "
    r"time of the model on NVIDIA H100 GPUs. Best values are in bold.}\label{tab:baselines}%",
    r"\begin{tabular}{@{}lcccccc@{}}",
    r"\toprule",
    r"\multirow{2}{*}{Model} & \multicolumn{2}{c}{$\mathcal{D}_{\mathrm{test}}$} & \multicolumn{2}{c}{$\mathcal{D}_{\mathrm{opt}}$} & "
    r"\multirow{2}{*}{$\mathrm{pct}_{\mathrm{success}}$} & \multirow{2}{*}{GPU-h} \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
    r" & MAE$_E$ & MAE$_F$ & MAE$_E$ & MAE$_F$ & & \\",
    r"\midrule",
]
for i, r in t.iterrows():
    lines.append(" & ".join([r.model, cell(i, "e_init", 2), cell(i, "f_init", 3), cell(i, "e_final", 2),
                             cell(i, "f_final", 3), cell(i, "success", 1), f"{r.gpu_hours:.0f}"]) + r" \\")
lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]
OUT.with_suffix(".tex").write_text("\n".join(lines) + "\n")
print("saved", OUT.with_suffix(".tex"))
