"""Table S3: conformations selected by active learning and by random sampling.

Median largest atomic DFT force of the selected conformations from replay_buffers.csv.

Per run (5000 DFT calculation attempts): conformations in the selected set, distinct molecules, share of the
selected conformations that comes from molecules selected more than once, molecules selected in 3 or more
different cycles, max selections of one molecule (paper/derived/buffer_stats.csv, written by
paper/derive_mae_buffer.py).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT.parent / "AL_for_optim_bench" / "tables" / "table_acquired"

GROUPS = [  # rows of one block: label, run_key
    [("GOLF", "golf_openff"), ("LLPR", "llpr_energy"), ("RS", "random_plain")],
    [("MVE", "mve"), ("RS", "random_mve")],
    [("DE", "de"), ("RS", "random_de")],
    [("Ensemble of heads", "ens_heads"), ("RS", "random_ens_heads")],
]
BASE = ["DimeNet++", "MVE", "DE", "Ensemble of heads"]

buf = pd.read_csv(ROOT / "paper" / "derived" / "buffer_stats.csv").set_index("run_key")
cost = pd.read_csv(DATA / "run_cost_summary.csv").set_index("run_key")
rb = pd.read_csv(DATA / "replay_buffers.csv", usecols=["run_key", "max_force_norm_kcalmol_per_A"])
HA2KCAL = 627.509474  # forces are reported in 10^-3 Hartree/A
fmed = 1e3 * rb.groupby("run_key").max_force_norm_kcalmol_per_A.median() / HA2KCAL
test_set = pd.read_csv(DATA / "test_set.csv")
test = 1e3 * test_set.loc[test_set.conformation_id.ne(1145), "initial_max_force_norm_ha_per_A"].median()

rows, lines = [], [
    r"\begin{table}[h]",
    r"\caption{Conformations selected by active learning and by random sampling. Every run starts from "
    r"the pretrained model given in the first column and makes 5000 DFT calculation attempts. Accepted: "
    r"conformations retained after the DFT calculation and the force filter. "
    r"Molecules: number of distinct molecules among them; repeated: share of the "
    r"accepted conformations that come from molecules selected more than once, in \%; $\ge 3$ cycles: molecules selected in "
    r"three or more different cycles; max: largest number of selections of one molecule; $\tilde F_{\max}$: median of the "
    r"largest atomic DFT force $\max_i \|\mathbf{F}_i\|$ of the accepted conformations, in $10^{-3}$\,Hartree/\AA. "
    rf"For the starting conformations of $\mathcal{{D}}_{{\mathrm{{test}}}}$ $\tilde F_{{\max}} = {test:.0f} \times 10^{{-3}}$\,Hartree/\AA.}}\label{{tab:acquired}}%",
    r"\setlength{\tabcolsep}{2.7pt}",
    r"\begin{tabular}{@{}llcccccc@{}}",
    r"\toprule",
    r"Pretrained & Selection & Accepted & Molecules & Repeated, \% & $\ge 3$ cycles & Max & "
    r"$\tilde F_{\max}$ \\",
    r"\midrule",
]
for gi, (base, group) in enumerate(zip(BASE, GROUPS)):
    if gi:
        lines.append(r"\midrule")
    for k, (label, run_key) in enumerate(group):
        b, c = buf.loc[run_key], cost.loc[run_key]
        sel = (c.calibration_h + c.llpr_recompute_h + c.rollout_h) * c.n_gpus
        rows.append(dict(base=base, acquisition=label, run_key=run_key, n_buffer=int(b.n_buffer),
                         n_molecules=int(b.n_molecules), repeated_pct=100 * b.share_repeated,
                         n_mol_3plus=int(b.n_mol_3plus_cycles), max_per_molecule=int(b.max_per_molecule),
                         cost_gpu_h=sel, median_fmax_1e3_ha_per_A=fmed[run_key]))
        lines.append(" & ".join([base if k == 0 else "", label, f"{int(b.n_buffer):,}".replace(",", r"\,"),
                                 f"{int(b.n_molecules):,}".replace(",", r"\,"), f"{100 * b.share_repeated:.0f}",
                                 str(int(b.n_mol_3plus_cycles)), str(int(b.max_per_molecule)), f"{fmed[run_key]:.1f}"]) + r" \\")
lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]
t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT.with_suffix(".csv"), index=False)
OUT.with_suffix(".tex").write_text("\n".join(lines) + "\n")
print(t.round(1).to_string())
print("saved", OUT.with_suffix(".tex"))
