#!/bin/bash
# MLSpace 4-GPU job: nabla-large pretrain of the dual-head MVE model, 500 epochs.
# Gaussian NLL on BOTH the energy and the force residual, beta_nll 1.0 on each,
# so one checkpoint carries two independent uncertainty heads and the
# acquisition signal is chosen at inference instead of at training time.
#
# beta_nll 1.0 picked from the 30-epoch sweep (run_MLSpace_dual_nll_sweep.sh):
# best force calibration (overconfidence 1.14 vs 1.54 at 0.5 and 1.76 at 0.0,
# where 1.0 is ideal) and best per-molecule force-error ranking (Spearman 0.701
# vs 0.677 / 0.585). It is also the only value at which energy_loss_coef and
# force_loss_coef actually set the branch balance -- below 1.0 the leftover
# 1/variance factors do, and at beta 0.0 that reached 1.3e7 in favour of forces.
#
# Loss weights are 0.1/1.0 (10:1 toward forces), not default_trainer's 100:1 --
# see mve_dual_nll_trainer.yaml for the precedent and for why the sweep's force
# headroom is the right thing to spend on the energy axis.
#
# 4 GPU / batch 64, matching the mve_energy and deep_evidential_energy baselines
# so the checkpoints stay comparable. NOT the sweep's 2 GPU.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_baseline_mve_dual_full.txt) 2>&1
echo "=== job start $(date -u) on $(hostname) ==="

# Find and source conda
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    source "/opt/conda/etc/profile.d/conda.sh"
else
    CONDA_BASE=$(conda info --base 2>/dev/null || echo "")
    if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    else
        echo "Error: Could not find conda installation" >&2
        exit 1
    fi
fi
echo "[step] conda sourced OK"

conda activate golf_env
echo "[step] conda activate golf_env OK ; python=$(which python)"
pip install wandb
echo "[step] pip install wandb OK"

# No internet on the cluster; sync later with `wandb sync wandb/offline-run-*`.
export WANDB_MODE=offline

echo "[step] launching run.sh -> train_baseline_mve_dual_large.yaml"
./run.sh 0,1,2,3 train_baseline_mve_dual_large.yaml &> logs/log_baseline_mve_dual.txt
echo "[step] run.sh exited with code $?"
