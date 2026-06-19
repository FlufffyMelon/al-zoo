# GOLF autoresearch

Iterative hyperparameter search for the active-learning (AL) fine-tuning recipe,
adapted from karpathy/autoresearch to a two-stage, human-in-the-loop workflow.

## Goal / metric

Maximize **success_pct** (primary) on the DFT evaluation; **avg_pct_optimized_energy**
is the secondary tie-breaker. Both are recorded in `results.tsv`.

Reference points (`baseline_eval.json`): the pre-training (epoch 500 MVE) model
scores success_pct 83.66 / avg_pct_optimized_energy 99.58. The user's first REAL
AL run scored 88.54 / 99.93. NOTE: the simulation (replay of a saved buffer, no
DFT collection) optimizes a proxy and its absolute numbers are NOT directly
comparable to the real-AL numbers — compare sim experiments against each other,
with the sim control (exp01) as the in-sim baseline.

## Per-experiment pipeline (each on its own MLSpace task, submitted manually)

1. **Fine-tune** (2 GPUs): `experiments/<id>/finetune.sh` -> `run_finetune.sh` ->
   `scripts/training/simulate_active_learning.py`. Writes checkpoints + logs to
   `autoresearch/runs/<id>/`, including a stable `light_cp_epoch_final_nnp`.
   Logs to ClearML project `golf-autoresearch`.
2. **Eval** (1 GPU, separate task, run after fine-tune finishes):
   `experiments/<id>/eval.sh` -> `run_eval.sh` -> DFT eval of
   `runs/<id>/light_cp_epoch_final_nnp` (needs the redis/DFT workers up). Writes
   `runs/<id>/metrics.json` (parsed success_pct etc.).

## Parallelism

10 GPUs available, each fine-tune uses 2 -> up to 5 fine-tunes run concurrently
(one round). Evals are separate 1-GPU tasks launched as each fine-tune finishes.

## The loop (human-in-the-loop)

1. Agent proposes a round of up to 5 experiments and writes their
   `experiments/<id>/{finetune.sh,eval.sh}` wrappers.
2. Human submits the 5 fine-tunes via `submit.py` (run where `client_lib` is
   importable, like GOLF-launcher.ipynb): `python submit.py finetune exp01 ... exp05`.
   The `.sh` files are the job BODY — do NOT run them directly; that only runs
   the workload locally and never registers a job on MLSpace.
3. As each finishes, human submits the matching eval: `python submit.py eval exp01`.
4. Human reports completion; agent reads `runs/<id>/metrics.json`, fills the row
   in `results.tsv` with metrics + status (`keep`/`discard`/`crash`) + a short
   rationale, then proposes the next round informed by the results.

## Tunable hyperparameters (SIM_* env vars set by each finetune.sh)

base_lr, min_lr, warmup_lr, warmup_fraction (scheduler); num_epochs_per_cycle;
replay_buffer_sample_pct; number_of_base_dataset_samples; conformations_per_cycle
(conformations added to the training set per AL iteration);
reset_optimizer_per_cycle (reset vs. carry over optimizer state each cycle).

## Files

```
autoresearch/
  README.md            this file (the protocol)
  results.tsv          source-of-truth results table
  baseline_eval.json   pre-training reference metrics
  run_finetune.sh      generic fine-tune MLSpace binary (env-driven)
  run_eval.sh          generic eval MLSpace binary (env-driven)
  submit.py            registers finetune/eval jobs on MLSpace (client_lib.Job)
  parse_eval.py        eval.log -> metrics.json
  experiments/<id>/    per-experiment finetune.sh + eval.sh (+ metrics.json copy)
  runs/<id>/           checkpoints, finetune.log, eval.log, metrics.json (runtime)
```
