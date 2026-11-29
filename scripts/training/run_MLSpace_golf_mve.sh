#!/bin/bash

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
# Find and source conda
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    source "/opt/conda/etc/profile.d/conda.sh"
else
    # Try to find conda in PATH
    CONDA_BASE=$(conda info --base 2>/dev/null || echo "")
    if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    else
        echo "Error: Could not find conda installation" >&2
        exit 1
    fi
fi

# Activate environment
conda activate golf_env
pip install wandb

# wandb runs fully offline on the cluster (no internet). Run files are written
# to a local `wandb/` dir; sync later with `wandb sync wandb/offline-run-*`.
export WANDB_MODE=offline

# Run training
# ./run.sh 0,1 train_baseline_checkpoint.yaml &> log_baseline.txt
mkdir -p logs/
# ./run.sh 0,1 train_GOLF_mve_test.yaml &> logs/log_golf_mve_test.txt
# ./run.sh 0,1 train_GOLF_mve_final.yaml &> logs/log_golf_mve_final.txt
./run.sh 0,1 train_GOLF_mve_adaptive.yaml &> logs/log_golf_mve_adaptive.txt

