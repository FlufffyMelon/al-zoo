# (Journal of Cheminformatics) Active learning does not outperform random sampling for molecular geometry optimization with neural network potentials

<p align="left">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-yellow.svg"></a> <a href="https://github.com/AIRI-Institute/GOLF"><img alt="Built on GOLF" src="https://img.shields.io/badge/built%20on-GOLF-blueviolet"></a>
</p>

This repository is the official implementation of the paper:
> Semenchuk, A., Tsypin, A., Khrabrov, K., and Kadurin, A. (2026). <br>
> **Active learning does not outperform random sampling for molecular geometry optimization with neural network potentials.** <br>
> *Journal of Cheminformatics*, submitted to the collection "AI and XAI in Drug Discovery" (DOI: `[TODO: paper DOI]`).

**The evaluation results, the selected conformations, the final geometries and the model checkpoints of all runs are archived in the data deposit: `[TODO: Zenodo deposit DOI]`. The repository contains the code, the configuration files of all runs and the scripts that produce the figures and tables of the article. The source LMDB datasets are not part of either; see [Reproducing a paper run](#reproducing-a-paper-run).**

**al-zoo** is a benchmark of active-learning (AL) strategies for molecular
geometry optimization with neural network potentials (NNPs), built on the
[GOLF](https://github.com/AIRI-Institute/GOLF) code base. Five AL methods —
mean-variance estimation (MVE), deep evidential regression, an ensemble of
prediction heads, last-layer prediction rigidity (LLPR), and the
force-field-guided GOLF — fine-tune a DimeNet++ model pretrained on the
[nablaDFT](https://pubs.acs.org/doi/10.1021/acs.jcim.3c01203) dataset by
querying DFT energies and forces along the model's own optimization
trajectories; every method is paired with a random-sampling control at the
same DFT budget.

## Results

Success rate $\mathrm{pct}_{\mathrm{success}}$ of the NNP geometry optimization
of the 1999 test conformations, before ($N = 0$) and after $N = 5000$ DFT
calculation attempts: the share of optimizations that end within the chemical
accuracy of 1 kcal/mol of the DFT reference minimum, one-sided. The paper
reports the full protocol and further metrics.

| Pretrained model | $N = 0$ | Active learning, $N = 5000$ | Random sampling, $N = 5000$ |
| --- | --- | --- | --- |
| DimeNet++ | 78.4 | GOLF 82.5 · LLPR 82.6 | 82.5 |
| MVE | 83.2 | 92.8 | 92.8 |
| Deep evidential | 18.7 | 90.9 | 90.1 |
| Ensemble of heads | 86.7 | 93.1 | 92.1 |

## Installation

```bash
conda env create -f environment.yml   # training / evaluation environment
conda activate al_zoo
```

The DFT backend runs [psi4](https://psicode.org/) and lives in a separate,
lightweight environment on the worker machines:

```bash
conda env create -f deploy/worker_env.yml   # psi4 from conda-forge
# or: ./scripts/install_env.sh
```

No GPU is needed for the paper table / figure scripts — any environment with
`pandas`, `matplotlib`, `pyarrow` works.

## Quickstart

### Run one AL loop

```bash
# single GPU:
python run.py --config-name train_GOLF_mve_prod5k.yaml
# multi-GPU (torchrun):
./scripts/training/run.sh 0,1 train_GOLF_mve_prod5k.yaml
```

The nine `configs/train_GOLF_*_prod5k.yaml` files are the paper's production
runs (MVE / deep evidential / ensemble of heads / LLPR / OpenFF-GOLF and their
random-sampling controls; the off-paper ablations stay in `configs/` as well).
A run needs:

- **Datasets.** `db_path` / `eval_db_path` point to LMDBs described below
  ([Reproducing a paper run](#reproducing-a-paper-run)).
- **A DFT backend.** The active-learning loop requests energies/forces through
  a Redis queue served by psi4 workers: start the queue with
  `./scripts/run_server.sh` on the GPU machine, deploy workers with
  `deploy/deploy_workers.sh`, and point the configs at it. Alternatively,
  `configs/genuine_oracle/dataset_genuine_oracle.yaml` reads labels from a
  precomputed LMDB instead of calling DFT.
- **A pretrained baseline checkpoint** (`load_baseline` in the config).

Paths and the Redis endpoint are parameterized:

| Variable | Default | Meaning |
|---|---|---|
| `AL_ZOO_ROOT` | `.` | root for `db_path`, `eval_db_path`, `log_dir`, `load_baseline` paths |
| `REDIS_HOST` | `localhost` | Redis queue of the DFT worker pool |
| `WANDB_API_KEY` / `WANDB_MODE` | — | wandb login; the paper's cluster runs used `WANDB_MODE=offline` |

### Evaluate a checkpoint

```bash
python run.py --config-name evaluate_mve_prod5k.yaml
```

`configs/evaluate_*_prod5k.yaml` reproduce the paper's evaluations of the AL
checkpoints against the DFT oracle; `configs/evaluate_neural.yaml` and
`configs/evaluate_baseline.yaml` evaluate an NNP against stored labels without
any DFT calls.

### Regenerate a paper table or figure

The scripts in `paper/tables/` and `paper/figures/` rebuild every table and
figure of the article from the CSVs of the data deposit. Unpack the deposit at
the repository root as `paper_data/al_paper_data_<date>/`, then for example:

```bash
python paper/tables/table1_baselines.py     # Table 1
python paper/figures/fig4_random.py         # Fig. 4
```

The scripts write their output into the sibling directory
`../AL_for_optim_bench/{tables,figures}/` (the layout used while writing the
manuscript) — create it once, or adjust the `OUT` constant at the top of a
script. Intermediate CSVs computed from the deposit are checked in under
`paper/derived/`; `paper/derive_*.py` rebuild them.

## Reproducing a paper run

Each `*_prod5k.yaml` config corresponds to one run of the paper; the data
deposit contains, for every run, the fully resolved Hydra config
(`configs_resolved/`), per-cycle metrics, replay buffers and the evaluation
results. To rerun from scratch you additionally need:

1. **The training dataset** — the nablaDFT "large" train split with forces
   (`data/train_large_fn10.lmdb`) and the evaluation set
   (`data/test_trajectories_initial.lmdb`). Build them with the
   `scripts/utils/*lmdb*.py` helpers from a
   [nablaDFT](https://github.com/AIRI-Institute/nablaDFT) download
   (`pip install nabladft`); the deposit's `dataset_composition.csv` and
   `dataset_filter_stats.json` document the exact composition and filtering
   (force-norm cap `fn10`, test trajectories of the 2000-molecule test set).
2. **A pretrained baseline checkpoint** — train one with the
   `configs/train_baseline_*.yaml` configs (Table S1 of the paper lists the
   exact training details; `baseline_training_runs.csv` in the deposit logs
   the wall time), or take it from the data deposit if provided there.

## Repository layout

```
GOLF/               the package: env, models (incl. uncertainty heads), AL pipelines
configs/            Hydra configs; the paper's runs are the *_prod5k.yaml files
distributed_dft/    Redis-based psi4 DFT worker pool (server, worker, reaper)
deploy/             worker deployment (hosts.ini template, worker conda env)
scripts/
  training/         per-run launchers (torchrun wrapper + one launcher per paper run)
  dft_lbfgs/        DFT-LBFGS recompute of the reference trajectories
  utils/            dataset-building and analysis helpers
  analyze_uncertainty/  post-hoc uncertainty analysis of checkpoints
paper/
  tables/           scripts that produce the article's tables
  figures/          scripts that produce the article's figures
  derive_*.py       derive the intermediate CSVs in paper/derived/ from the deposit
  derived/          intermediate CSVs consumed by the table/figure scripts
environment.yml     training / evaluation environment (exact paper-run pins)
deploy/worker_env.yml   psi4 worker environment
```

## License and citation

The code is released under the [MIT license](LICENSE). al-zoo builds on the
MIT-licensed [GOLF](https://github.com/AIRI-Institute/GOLF) implementation of
Tsypin et al., ICLR 2024; the original copyright notice is preserved in the
license file.

If you use al-zoo in your work, please cite:

```bibtex
@article{semenchuk2026alzoo,
  title   = {Active learning does not outperform random sampling for molecular
             geometry optimization with neural network potentials},
  author  = {Semenchuk, Alexey and Tsypin, Artem and Khrabrov, Kuzma and Kadurin, Artur},
  journal = {Journal of Cheminformatics},
  year    = {2026},
  doi     = {TODO: paper DOI}
}
```
