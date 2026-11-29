"""Table S1 (supplementary): training details of the four baseline models.

Loss and weights for energy / forces, per-GPU batch, number of GPUs, epochs and GPU-hours of the training run(s) of
the baseline checkpoint (configs_resolved/baselines/*.yaml, baseline_training_runs.csv). The AL fine-tuning uses the
same losses and weights.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT.parent / "AL_for_optim_bench" / "tables" / "tableS1_training"

# label, loss energy / forces, weights energy / forces, per-GPU batch, wandb ids of the training run(s)
FAMILIES = [
    ("DimeNet++",         "MSE / MSE", "0.01 / 1", 64, ["pi3k6u19"]),
    ("MVE",               "MSE / NLL", "1 / 0.01", 64, ["e8iyfq92"]),
    ("DE",                "MAE / NIG", "1 / 0.01", 64, ["h5iqzzay", "80khzuf8"]),
    ("Ensemble of heads", "MSE / NLL", "1 / 0.01", 32, ["2t72jyko"]),
]
runs = pd.read_csv(DATA / "baseline_training_runs.csv")

rows = []
for label, loss, weights, batch, wandb_ids in FAMILIES:
    r = runs[runs.wandb_run.str.contains("|".join(wandb_ids))]
    assert len(r) == len(wandb_ids), (label, len(r))
    rows.append(dict(model=label, loss=loss, weights=weights, batch_per_gpu=batch, n_gpus=int(r.n_gpus.iloc[0]),
                     epochs=int(r.last_epoch.sum()), gpu_hours=float((r.wall_h * r.n_gpus).sum())))
t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT.with_suffix(".csv"), index=False)
print(t.round(1).to_string())

lines = [
    r"\begin{table}[h]",
    r"\caption{Training of the pretrained models on $\nabla^2$DFT train-large. Loss and its weights are given for "
    r"energy / forces; NLL is the Gaussian negative log-likelihood of the forces, NIG is the Normal-Inverse-Gamma "
    r"negative log-likelihood of deep evidential regression. Batch is per GPU; the ensemble of heads (3 heads) uses a "
    r"twice smaller batch to fit in memory. All models were trained on NVIDIA H100 GPUs. The fine-tuning during active "
    r"learning uses the same losses and weights.}\label{tab:si_training}%",
    r"\begin{tabular}{@{}lcccccc@{}}",
    r"\toprule",
    r"Model & \begin{tabular}[b]{@{}c@{}}Loss\\$E$ / $F$\end{tabular} & "
    r"\begin{tabular}[b]{@{}c@{}}Weights\\$E$ / $F$\end{tabular} & Batch & GPUs & Epochs & GPU-h \\",
    r"\midrule",
]
for _, r in t.iterrows():
    lines.append(" & ".join([r.model, r.loss, r.weights, str(r.batch_per_gpu), str(r.n_gpus), str(r.epochs),
                             f"{r.gpu_hours:.0f}"]) + r" \\")
lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]
OUT.with_suffix(".tex").write_text("\n".join(lines) + "\n")
print("saved", OUT.with_suffix(".tex"))
