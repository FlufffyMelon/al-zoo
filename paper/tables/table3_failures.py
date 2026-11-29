"""Table 5: outcomes of the optimizations before and after active learning (5000 DFT calculation attempts).

Categories (failure_analysis/FAILURE_ANALYSIS.md, aggregated in paper/derived/metrics_by_run.csv by
derive_metrics.py, v3 definitions): lower conformer (E_res < -1 kcal/mol), same (|E_res| < 1 kcal/mol),
near miss (intact molecule, 1 < E_res <= 3 kcal/mol), miss (intact molecule, E_res > 3 kcal/mol) and
no DFT result (the molecule breaks into fragments or the DFT calculation fails; both count as
unsuccessful). Shares of the 1999 test optimizations of D_test in %, so every column of a block sums
with the others to 100. The last row of every block is random sampling from the same pretrained model.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT.parent / "AL_for_optim_bench" / "tables" / "table3_failures"

GROUPS = [  # rows of one block: label, run_key, n_confs
    [("DimeNet++ (pretrained)", "llpr_energy", 0), ("GOLF", "golf_openff", 5000), ("LLPR", "llpr_energy", 5000),
     ("RS", "random_plain", 5000)],
    [("MVE (pretrained)", "mve", 0), ("MVE", "mve", 5000), ("RS", "random_mve", 5000)],
    [("DE (pretrained)", "de", 0), ("DE", "de", 5000), ("RS", "random_de", 5000)],
    [("Ensemble of heads (pretrained)", "ens_heads", 0), ("Ensemble of heads", "ens_heads", 5000),
     ("RS", "random_ens_heads", 5000)],
]
COLS = [("lower_pct", 1), ("success_abs_pct", 1), ("near_miss_pct", 1), ("miss_gt3_pct", 1), ("no_dft_pct", 2)]

m = pd.read_csv(ROOT / "paper" / "derived" / "metrics_by_run.csv").set_index(["run_key", "n_confs"])

rows, lines = [], [
    r"\begin{table}[h]",
    r"\caption{Outcomes of the optimizations of the 1999 test conformations $\mathcal{D}_{\mathrm{test}}$ before active "
    r"learning and after 5000 DFT calculation attempts, as percentages of all optimizations. The last row of each "
    r"block is random sampling at the same budget. Lower conformer: the optimization ends below the DFT reference "
    r"minimum, $E^{\mathrm{res}} < -1.59\times10^{-3}$\,Hartree ($-1$\,kcal/mol). Same: the final energy is within "
    r"the chemical accuracy of the reference, $-1.59\times10^{-3} \le E^{\mathrm{res}} < 1.59\times10^{-3}$\,Hartree "
    r"($\pm1$\,kcal/mol). A near miss ends with an intact molecule and "
    r"$1.59\times10^{-3} \le E^{\mathrm{res}} \le 4.78\times10^{-3}$\,Hartree (1 to 3\,kcal/mol). A miss ends with an "
    r"intact molecule and $E^{\mathrm{res}} > 4.78\times10^{-3}$\,Hartree (3\,kcal/mol). No DFT result: the "
    r"optimization ends without a DFT energy, because the molecule breaks into fragments or the DFT calculation "
    r"fails; such optimizations count as unsuccessful. $\mathrm{pct}_{\mathrm{success}}$ in "
    r"Table~\ref{tab:baselines} and in Table~S2 of Additional file~1 is the sum of the first two outcome columns.}\label{tab:failures}%",
    r"\begin{tabular}{@{}lccccc@{}}",
    r"\toprule",
    r"Model & \shortstack{Lower\\conformer} & Same & Near miss & Miss & \shortstack{No DFT\\result} \\",
    r"\midrule",
]
for gi, group in enumerate(GROUPS):
    if gi:
        lines.append(r"\midrule")
    for label, run_key, n in group:
        r = m.loc[(run_key, n)]
        rows.append(dict(label=label, run_key=run_key, n_confs=n, **{c: r[c] for c, _ in COLS}))
        lines.append(" & ".join([label] + [f"{r[c]:.{nd}f}" for c, nd in COLS]) + r" \\")
lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]

t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT.with_suffix(".csv"), index=False)
OUT.with_suffix(".tex").write_text("\n".join(lines) + "\n")
print(t.round(2).to_string())
print("saved", OUT.with_suffix(".tex"))
