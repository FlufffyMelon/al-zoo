"""Table S2 (supplementary): composition of the conformations selected by active learning and by random acquisition.

Per run (5000 DFT calls): conformations in the replay buffer, distinct molecules, share of the buffer that comes from
molecules selected more than once, molecules selected in 3 or more different cycles, max selections of one molecule
(paper/derived/buffer_stats.csv, written by paper/derive_mae_buffer.py), and the selection cost in GPU-hours
(run_cost_summary.csv, as in Table 2).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT.parent / "AL_for_optim_bench" / "tables" / "tableS2_acquisition"

GROUPS = [  # rows of one block: label, run_key
    [("GOLF", "golf_openff"), ("LLPR", "llpr_energy"), ("Random", "random_plain")],
    [("MVE", "mve"), ("Random", "random_mve")],
    [("DE", "de"), ("Random", "random_de")],
    [("Ensemble of heads", "ens_heads"), ("Random", "random_ens_heads")],
]
BASE = ["DimeNet++", "MVE", "DE", "Ensemble of heads"]

buf = pd.read_csv(ROOT / "paper" / "derived" / "buffer_stats.csv").set_index("run_key")
cost = pd.read_csv(DATA / "run_cost_summary.csv").set_index("run_key")

rows, lines = [], [
    r"\begin{table}[h]",
    r"\caption{Conformations selected by active learning and by random acquisition from the same baseline model "
    r"(5000 DFT calculations per run). Added: conformations added to the acquired set (the rest failed in DFT or "
    r"were removed because of large forces); molecules: number of distinct molecules among them; repeated: share of the "
    r"added conformations that come from molecules selected more than once, in \%; $\ge 3$ cycles: molecules selected in three or "
    r"more different active learning cycles; max: largest number of selections of one molecule. Acquisition cost as in "
    r"Table~\ref{tab:al_final}.}\label{tab:si_acquisition}%",
    r"\begin{tabular}{@{}llcccccc@{}}",
    r"\toprule",
    r"Baseline & Acquisition & Added & Molecules & Repeated, \% & $\ge 3$ cycles & Max & "
    r"\begin{tabular}[b]{@{}c@{}}Acquisition\\cost, GPU-h\end{tabular} \\",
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
                         cost_gpu_h=sel))
        lines.append(" & ".join([base if k == 0 else "", label, f"{int(b.n_buffer):,}".replace(",", r"\,"),
                                 f"{int(b.n_molecules):,}".replace(",", r"\,"), f"{100 * b.share_repeated:.0f}",
                                 str(int(b.n_mol_3plus_cycles)), str(int(b.max_per_molecule)), f"{sel:.1f}"]) + r" \\")
lines += [r"\botrule", r"\end{tabular}", r"\end{table}"]
t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT.with_suffix(".csv"), index=False)
OUT.with_suffix(".tex").write_text("\n".join(lines) + "\n")
print(t.round(1).to_string())
print("saved", OUT.with_suffix(".tex"))
