"""Table S3 (reworked): the accepted conformations and the uniqueness of the selected molecules.

Per run (5000 DFT calculation attempts), from replay_buffers.csv (one row = one accepted conformation):
  Accepted   -- conformations retained after the DFT calculation and the force filter;
  Unique, %  -- 100 * distinct molecules (moses_id) / accepted;
  >=3 sel., % -- molecules selected three or more times, in % of the repeated molecules (selected >= 2 times;
                 counted by the number of selections of a molecule, not by the number of distinct cycles).
The Molecules / Repeated / Max / F_max columns of the old table_acquired.py are not included; the old script is kept.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper_data" / "al_paper_data_20261021"
OUT = ROOT.parent / "AL_for_optim_bench" / "tables" / "tableS3_selected"

GROUPS = [  # rows of one block: label, run_key
    [("GOLF", "golf_openff"), ("LLPR", "llpr_energy"), ("RS", "random_plain")],
    [("MVE", "mve"), ("RS", "random_mve")],
    [("DE", "de"), ("RS", "random_de")],
    [("Ensemble of heads", "ens_heads"), ("RS", "random_ens_heads")],
]
BASE = ["DimeNet++", "MVE", "DE", "Ensemble of heads"]

rb = pd.read_csv(DATA / "replay_buffers.csv", usecols=["run_key", "moses_id"])
stats = pd.read_csv(ROOT / "paper" / "derived" / "buffer_stats.csv").set_index("run_key")

rows, lines = [], [
    "% Table S3: conformations accepted by active learning and by random sampling in 5000 DFT calculation attempts.",
    "% Unique: distinct molecules among the accepted conformations, % of accepted. >=3 sel.: molecules selected",
    "% three or more times, % of the repeated molecules (selected at least twice).",
    r"\setlength{\tabcolsep}{2.7pt}",
    r"\begin{tabular}{@{}llccc@{}}",
    r"\toprule",
    r"Pretrained & Selection & Accepted & Unique, \% & $\ge 3$ sel., \% \\",
    r"\midrule",
]
for gi, (base, group) in enumerate(zip(BASE, GROUPS)):
    if gi:
        lines.append(r"\midrule")
    for k, (label, run_key) in enumerate(group):
        d = rb[rb.run_key == run_key]
        picks = d.groupby("moses_id").size()
        accepted, unique = len(d), d.moses_id.nunique()
        repeated = (picks >= 2).sum()
        ge3 = int((picks >= 3).sum())
        assert accepted == int(stats.loc[run_key, "n_buffer"]) and unique == int(stats.loc[run_key, "n_molecules"]), run_key
        rows.append(dict(base=base, acquisition=label, run_key=run_key, accepted=accepted,
                         unique_pct=100 * unique / accepted, ge3_of_repeated_pct=100 * ge3 / repeated))
        lines.append(" & ".join([base if k == 0 else "", label, f"{accepted:,}".replace(",", r"\,"),
                                 f"{100 * unique / accepted:.1f}", f"{100 * ge3 / repeated:.1f}"]) + r" \\")
lines += [r"\botrule", r"\end{tabular}"]

t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT.with_suffix(".csv"), index=False)
OUT.with_suffix(".tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print()
print(t.round(1).to_string())
print("saved", OUT.with_suffix(".tex"))
