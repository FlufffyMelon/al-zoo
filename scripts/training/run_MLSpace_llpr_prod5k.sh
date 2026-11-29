#!/bin/bash
# MLSpace 2-GPU job: GOLF active learning with LLPR uncertainty, 5k conformations.
# Mirrors run_MLSpace_golf_mve_prod5k.sh but selects the LLPR stack.
#
# Each AL cycle recomputes the LLPR covariance and recalibrates alpha on a
# held-out split (both stratified over base LMDB + replay buffer) *before* the
# uncertainty threshold is calibrated — see _llpr_recompute in GOLF/pipelines.py.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_golf_llpr_prod5k_full.txt) 2>&1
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

echo "[step] launching run.sh -> train_GOLF_llpr_prod5k.yaml"
./run.sh 0,1 train_GOLF_llpr_prod5k.yaml &> logs/log_golf_llpr_prod5k.txt
echo "[step] run.sh exited with code $?"
