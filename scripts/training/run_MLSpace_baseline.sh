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
# conda install -y -n golf_env catboost

# Run training
# ./run.sh 0,1 train_baseline_checkpoint.yaml &> log_baseline.txt
./run.sh 0,1,2,3 train_baseline_large.yaml &> logs/log_baseline_large_4.txt
# ./run.sh 0,1,2,3 train_baseline.yaml &> log_baseline_medium_test.txt
