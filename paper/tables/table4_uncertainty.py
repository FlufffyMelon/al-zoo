"""Table 4: does the uncertainty used for selection rank the true error of the model?

Spearman correlation between sigma (the signal each method used for acquisition) and the matched true error
(max atomic force error for MVE, DE and the ensemble of heads; |E_pred - E_DFT| for LLPR).
- D_test: the 1999 starting conformations of the filtered test set, one value per checkpoint.
- D_traj: Spearman over the conformations of one DFT optimization trajectory, median over the 1999
  trajectories. The whole trajectory of conformation 1145 is excluded from all datasets (S1).
Checkpoints: the baseline model, the AL run and the random run from the same baseline, both at 5000 DFT calculation attempts. LLPR at 5000 uses the final weights with a fresh covariance fit (llpr_energy_N5000_refit, see
UNCERTAINTY_SUMMARY.md). Data: paper_data/al_paper_data_20261021/uncertainty_v2/dft_traj_sigma.parquet.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
UNC = ROOT / "paper_data" / "al_paper_data_20261021" / "uncertainty_v2"
OUT = ROOT.parent / "AL_for_optim_bench" / "tables" / "table4_uncertainty"

# label, checkpoints (baseline, AL, random)
METHODS = [
    ("LLPR",              ("llpr_energy_N0", "llpr_energy_N5000_refit", "random_plain_N5000")),
    ("MVE",               ("mve_N0", "mve_N5000", "random_mve_N5000")),
    ("DE",                ("de_N0", "de_N5000", "random_de_N5000")),
    ("Ensemble of heads", ("ens_heads_N0", "ens_heads_N5000", "random_ens_heads_N5000")),
]
COLS = [("spearman_step0", "start"), ("within_traj_spearman_median", "traj")]
STATES = ["before", "al", "random"]

columns = ["checkpoint", "conformation_id", "step", "sigma_E_kcalmol", "err_E_kcalmol",
           "sigma_F_max_kcalmolA", "err_F_max_kcalmolA"]
frames = pd.read_parquet(UNC / "dft_traj_sigma.parquet", columns=columns)
frames = frames.loc[~frames.conformation_id.eq(1145)]   # the whole trajectory of 1145 leaves D_traj (S1)


def correlations(checkpoint, label):
    columns = (['sigma_E_kcalmol', 'err_E_kcalmol'] if label == 'LLPR'
               else ['sigma_F_max_kcalmolA', 'err_F_max_kcalmolA'])
    selected = frames.loc[frames.checkpoint.eq(checkpoint), ['conformation_id', 'step', *columns]].dropna()
    start = selected.loc[selected.step.eq(0), columns]
    assert len(start) == 1999 and len(selected) == 115424
    start_rho = start.rank().corr().iloc[0, 1]

    group = selected.conformation_id
    ranks = selected.groupby(group)[columns].rank()
    ranks -= ranks.groupby(group).transform('mean')
    cross = (ranks.iloc[:, 0] * ranks.iloc[:, 1]).groupby(group).sum()
    squares = ranks.pow(2).groupby(group).sum()
    trajectory_rho = (cross / np.sqrt(squares.iloc[:, 0] * squares.iloc[:, 1])).median()
    return {"spearman_step0": start_rho, "within_traj_spearman_median": trajectory_rho}

rows, lines = [], [
    r"\begin{table}[h]",
    r"\caption{Spearman correlation between the uncertainty used for selection and the true error of the model. "
    r"$\mathcal{D}_{\mathrm{test}}$: over the starting conformations of the test set. "
    r"$\mathcal{D}_{\mathrm{traj}}$: over the conformations of one DFT optimization trajectory, median over the 1999 trajectories. "
    r"The uncertainty is $\sigma_F$, the maximum over atoms of the predicted force uncertainty, for MVE, DE and the "
    r"ensemble of heads, and $\sigma_E$ for LLPR; the error is the maximum over atoms of the force error and the "
    r"absolute energy error, respectively. Pretrained: the model before active learning; AL and RS: after 5000 DFT calculation attempts "
    r"by the method and by random sampling from the same pretrained model.}\label{tab:uncertainty}%",
    r"\begin{tabular}{@{}lcccccc@{}}",
    r"\toprule",
    r"\multirow{2}{*}{Method} & \multicolumn{3}{c}{$\mathcal{D}_{\mathrm{test}}$} & \multicolumn{3}{c}{$\mathcal{D}_{\mathrm{traj}}$} \\",
    r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
    r" & Pretrained & AL & RS & Pretrained & AL & RS \\",
    r"\midrule",
]
for label, cks in METHODS:
    row = dict(method=label)
    vals = []
    by_checkpoint = {ck: correlations(ck, label) for ck in cks}
    for col, tag in COLS:
        for state, ck in zip(STATES, cks):
            v = by_checkpoint[ck][col]
            row[f"{tag}_{state}"] = v
            vals.append(f"{v:.2f}".replace("-", "$-$"))
    rows.append(row)
    lines.append(" & ".join([label] + vals) + r" \\")
lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]

t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT.with_suffix(".csv"), index=False)
OUT.with_suffix(".tex").write_text("\n".join(lines) + "\n")
print(t.round(2).to_string())
print("saved", OUT.with_suffix(".tex"))
