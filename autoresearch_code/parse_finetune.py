"""Parse an autoresearch finetune.log into the efficiency metrics for experiments.tsv.

Post-hoc analysis tool (NOT run inside the job). The finetune log format is stable,
so this lives in the harness dir rather than being commit-pinned like parse_eval.py.

Extracts the HARDWARE-INDEPENDENT learning-speed signals the README codifies:
  conv_epochs  global epoch (cycle-granular) at which al_eval/force_mae first reaches
               --target-force-mae (the CONTROL's final force_mae). Omit the flag on the
               control run itself; then this is reported as None and you read the
               control's own final_force_mae to use as every later run's target.
  iters        total gradient steps = sum of the max "Processed batch N/M" per epoch
               (deterministic given the code; insulated from wall-clock noise).
  ft_min       wall-clock minutes between first and last timestamped log line. COARSE,
               noisy compute-cost flag only.

Also reports final/best al_eval/force_mae and the epoch grid so a run can be sanity
checked against exp00.

Usage (run where the log lives, e.g. over ssh on the cluster):
    python parse_finetune.py --log /home/jovyan/semenchuk/ar_runs/exp00/finetune.log
    python parse_finetune.py --log .../expNN/finetune.log --target-force-mae 0.000478
"""
import argparse
import json
import re
from datetime import datetime

TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3})")
BATCH_RE = re.compile(r"Processed batch (\d+)/(\d+)")
CYCLE_RE = re.compile(r"Training Epochs \[(\d+)-(\d+)\]/(\d+)")
FINISHED_RE = re.compile(r"Finished epoch (\d+)/(\d+), metrics:")


def _parse_ts(line):
    m = TS_RE.match(line)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(
        microsecond=int(m.group(2)) * 1000
    )


def _read_json_block(lines, start):
    """From the first '{' at/after `start`, return (obj, next_index) for one JSON object."""
    i = start
    while i < len(lines) and "{" not in lines[i]:
        i += 1
    if i >= len(lines):
        return None, start
    depth = 0
    buf = []
    while i < len(lines):
        buf.append(lines[i])
        depth += lines[i].count("{") - lines[i].count("}")
        i += 1
        if depth == 0:
            break
    try:
        return json.loads("".join(buf)), i
    except json.JSONDecodeError:
        return None, i


def parse(log_path, target_force_mae=None):
    with open(log_path, "r", errors="replace") as f:
        lines = f.readlines()

    total_epochs = None
    epochs = []          # list of {epoch, force_mae} per finished epoch (global)
    iters = 0
    first_ts = last_ts = None

    i = 0
    while i < len(lines):
        line = lines[i]

        ts = _parse_ts(line)
        if ts is not None:
            if first_ts is None:
                first_ts = ts
            last_ts = ts

        cm = CYCLE_RE.search(line)
        if cm:
            total_epochs = int(cm.group(3))

        bm = BATCH_RE.search(line)
        if bm:
            # max batch index of an epoch == optimizer steps that epoch (per rank).
            # "Processed batch M/M" is the last print; accumulate those.
            cur, tot = int(bm.group(1)), int(bm.group(2))
            if cur == tot:
                iters += tot

        fm = FINISHED_RE.search(line)
        if fm:
            obj, nxt = _read_json_block(lines, i + 1)
            if obj is not None:
                epochs.append(
                    {
                        "epoch": obj.get("epoch"),
                        "force_mae": obj.get("al_eval/force_mae"),
                        "loss": obj.get("al_eval/loss"),
                    }
                )
                i = nxt
                continue
        i += 1

    final_force_mae = epochs[-1]["force_mae"] if epochs else None
    best = min(
        (e for e in epochs if e["force_mae"] is not None),
        key=lambda e: e["force_mae"],
        default=None,
    )

    conv_epochs = None
    if target_force_mae is not None:
        for e in epochs:
            if e["force_mae"] is not None and e["force_mae"] <= target_force_mae:
                conv_epochs = e["epoch"]
                break

    ft_min = None
    if first_ts is not None and last_ts is not None:
        ft_min = round((last_ts - first_ts).total_seconds() / 60.0, 1)

    return {
        "epochs_completed": epochs[-1]["epoch"] if epochs else 0,
        "total_epochs": total_epochs,
        "conv_epochs": conv_epochs,
        "iters": iters,
        "ft_min": ft_min,
        "final_force_mae": final_force_mae,
        "best_force_mae": best["force_mae"] if best else None,
        "best_epoch": best["epoch"] if best else None,
        "curve": [(e["epoch"], e["force_mae"]) for e in epochs],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument(
        "--target-force-mae",
        type=float,
        default=None,
        help="control's final al_eval/force_mae; conv_epochs = first epoch reaching it",
    )
    ap.add_argument("--json", action="store_true", help="emit full JSON (incl. curve)")
    args = ap.parse_args()

    r = parse(args.log, args.target_force_mae)
    if args.json:
        print(json.dumps(r, indent=2))
    else:
        print(
            f"epochs={r['epochs_completed']}/{r['total_epochs']}  "
            f"conv_epochs={r['conv_epochs']}  iters={r['iters']}  ft_min={r['ft_min']}  "
            f"final_force_mae={r['final_force_mae']}  "
            f"best_force_mae={r['best_force_mae']}@{r['best_epoch']}"
        )
