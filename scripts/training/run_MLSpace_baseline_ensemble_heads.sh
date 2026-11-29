#!/bin/bash
# MLSpace 4-GPU job: nabla-large baseline for the ensemble-of-heads model.
#
# Objective mirrors the MVE baseline — plain MSE on energy, Gaussian NLL on
# forces — but the variance fed to the NLL is the across-head force variance,
# so head disagreement is trained to match the force residual.
#
# 3 heads, not 5: peak memory is 6.6 GiB + 13.9 GiB per head at batch_size 32,
# so 5 heads OOMs an 80 GiB A100. See configs/model/dimenetplusplus_ensemble_heads.yaml.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_baseline_ensemble_heads_full.txt) 2>&1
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

echo "[step] launching run.sh -> train_baseline_ensemble_heads_large.yaml"
./run.sh 0,1,2,3 train_baseline_ensemble_heads_large.yaml &> logs/log_baseline_ensemble_heads.txt
echo "[step] run.sh exited with code $?"
