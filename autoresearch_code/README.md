# GOLF autoresearch (code-level)

Open-ended autoresearch on the GOLF active-learning fine-tuning stack. Unlike the
legacy hyperparameter sweep in `../autoresearch/` (which only varied `SIM_*` env
vars over a fixed training script), here **the training code itself is fair game**:
model, MVE head, losses, optimizer, scheduler, replay-buffer logic, the AL
simulation pipeline, the uncertainty/calibration code — anything that affects how
the model is trained. The eval is the fixed, untouched judge.

Inspired by karpathy/autoresearch (editable `train.py`, fixed `prepare.py`,
single metric), adapted to an expensive, human-in-the-loop, git-driven loop.

## Goal / metric (unchanged)

Maximize **success_pct** (primary) on the DFT evaluation; **avg_pct_optimized_energy**
(secondary tie-breaker). Recorded per experiment in `experiments.tsv`.

Reference points (`../autoresearch/baseline_eval.json`):
- pre-training (epoch 500 MVE) model: success_pct **83.66** / avg_pct_opt_energy **99.58**
- first REAL AL run: success_pct **88.54** / avg_pct_opt_energy **99.93**

Caveat: fine-tuning runs in **simulation** (replay of a saved buffer, no live DFT
collection) — fast, but the training dynamics optimize a proxy. The eval IS real
DFT, so eval `success_pct` is comparable **across experiments**; compare every
experiment against the in-sim control (`exp00`, the unmodified baseline) and each
other, not against the real-AL number above.

## Efficiency / cost axis (secondary)

**Accuracy is the priority. Speed is a tie-breaker, never an override.** A real
accuracy win is kept regardless of cost; speed only decides between runs that are
accuracy-equivalent (within eval noise).

Don't reduce "speed" to wall-clock seconds — that number is confounded by cluster
load, the co-located neighbours on the node, and hardware, so a delta in it is not
attributable to the code change. Measure learning speed with **hardware-independent**
quantities and keep wall-time only as a coarse compute-cost flag:

| Column | What it is | Why it's representative |
|---|---|---|
| `conv_epochs` | epochs (cycles) to reach the **control's final validation force_mae** | the headline learning-speed number; same target for every run, so directly comparable. In-sim eval is per-cycle (`eval_freq=1` = every 24 epochs), so resolution is cycle-granular |
| `iters` | total gradient steps at end (`trainer.total_it`) | deterministic given the code; insulated from wall-clock noise. Reflects work done per epoch (e.g. a heavier loss or more replay samples raises iters/epoch) |
| `ft_min` | finetune wall-clock minutes | coarse, noisy **compute-cost** flag only — never the basis for keep/discard on its own |

Decision rule (applied in `experiments.tsv`):
1. **success_pct first.** Meaningful accuracy gain over `exp00` → keep, whatever the cost.
2. **Accuracy within noise → prefer faster learning:** fewer `conv_epochs`, then fewer `iters`.
3. `ft_min` is a tiebreaker and a cost-watch: flag changes that blow up compute for no accuracy gain.

## What is editable vs fixed

| Editable (the "train.py" of GOLF) | Fixed (the "prepare.py" / judge) |
|---|---|
| `GOLF/` training code: model, losses, trainer, schedulers, env, uncertainty, calibration | `scripts/training/evaluate_mve.yaml` + the DFT eval path |
| `configs/` (training configs the sim reads) | The eval metric definition (success_pct, avg_pct_opt_energy) |
| `scripts/training/simulate_active_learning.py` | The saved replay buffer / eval dataset |

If you change something that alters the eval contract, you've broken the
comparison — don't.

## Experiment = one git commit

Each experiment is a single self-contained change committed off the baseline tag
`ar-base`. The **commit hash is the experiment identity** — it is what gets
checked out and run on the cluster, so results are exactly reproducible and
concurrent experiments never interfere.

Per experiment:
- id: `expNN` (zero-padded, monotonic)
- branch: `ar/expNN-<slug>` (one commit off `ar-base`)
- the row in `experiments.tsv` records the **full commit hash**

### Why branches off a baseline (not a cumulative chain)

Experiments are **siblings off `ar-base`**, each testing one hypothesis in
isolation. After committing an experiment we roll the working tree back to
`ar-base` and start the next from clean. When an experiment wins, we later
rebase/cherry-pick it onto a new baseline and re-tag `ar-base` so subsequent
experiments build on the improvement.

## Isolation: commit-pinned checkouts (the crux)

The repo is a mutagen two-way clone of `sr006:/home/jovyan/semenchuk/al-zoo`, and
`.git` now syncs too. So every commit I make locally appears in the cluster's
`.git` shortly after. **Each job clones the repo at its pinned commit into an
isolated dir outside the synced tree and runs from there** — never from the live
synced working copy. This decouples a running job from (a) later mutagen syncs
when I roll back / start the next experiment, and (b) other concurrent jobs.

Locations on the cluster:
- **run outputs** (checkpoints, logs, metrics.json): `autoresearch_code/runs/<expNN>`
  **inside the repo** (mirrors the legacy `autoresearch/runs/` layout). This path is
  gitignored AND mutagen-excluded, so the heavy files stay on the cluster — they
  never sync to the laptop or get committed, but they live with the project.
- **isolated code checkout**: `/home/jovyan/semenchuk/ar_worktrees/<expNN>`
  (clone @ commit), kept OUTSIDE the repo on purpose — it's a full clone of al-zoo,
  so it must not be synced, committed, or nested inside `.git`.

I read results via
`ssh sr006 'cat /home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/<expNN>/metrics.json'`.

## The loop (human-in-the-loop)

1. **Implement.** From `ar-base`, I make ONE code change (a hypothesis from
   `program.md`).
2. **Commit + branch.** `git checkout -b ar/expNN-slug ar-base`, commit, capture
   the hash. I write `experiments/expNN/{finetune.sh,eval.sh}` (the JOB BODY:
   they export `AR_EXP_ID`, `AR_COMMIT=<hash>`, run dir, then `exec` the generic
   `run_finetune.sh` / `run_eval.sh`).
3. **Wait for sync.** Confirm mutagen is back to `Watching for changes` so the new
   commit exists in the cluster `.git` before submitting.
4. **Human submits finetune** (where `client_lib` is importable, e.g.
   GOLF-launcher.ipynb): `python submit.py finetune expNN`.
   The `.sh` files are the body — **do NOT run them directly.**
5. **Roll back + next.** I `git checkout ar-base` locally and start the next
   experiment while the job runs. Up to 5 finetunes (2 GPUs each) run concurrently.
6. **Eval.** When a finetune finishes, human submits `python submit.py eval expNN`
   (1 GPU; needs redis/DFT workers up).
7. **Record + decide.** Human reports completion; I read
   `ar_runs/<expNN>/metrics.json` (over ssh), fill the row in `experiments.tsv`
   with metrics + decision (`keep`/`discard`/`crash`) + a one-line rationale, then
   propose the next round.

## Parallelism

10 GPUs: each finetune uses 2 → up to 5 concurrent finetunes (one round). Evals
are separate 1-GPU jobs launched as finetunes finish.

## Files

```
autoresearch_code/
  README.md          this protocol
  program.md         research agenda / prioritized backlog of code-level ideas
  experiments.tsv    source-of-truth results table (id, commit hash, decision, metrics)
  run_finetune.sh    generic clone-isolated finetune binary (env-driven)
  run_eval.sh        generic clone-isolated DFT-eval binary (env-driven)
  parse_finetune.py  finetune-log parser -> efficiency metrics (conv_epochs/iters/ft_min)
  submit.py          registers finetune/eval jobs on MLSpace (client_lib.Job)
  experiments/<id>/  per-experiment finetune.sh + eval.sh wrappers
  runs/<id>/         run outputs (gitignored + mutagen-excluded; cluster-only contents)
```

`runs/<id>/` holds the heavy outputs (checkpoints, logs, metrics.json) next to the
project but out of git/mutagen. The throwaway code checkout (`ar_worktrees/`) stays
fully outside the repo on the cluster.
