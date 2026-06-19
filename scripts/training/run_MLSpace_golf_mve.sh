#!/bin/bash

set -e

cd /home/jovyan/semenchuk/al-zoo/scripts/training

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
pip install clearml==1.16.5

# ClearML credentials. The batch job runs with a different $HOME than the
# interactive session, so ~/clearml.conf is not found. Export the creds from an
# untracked file (create scripts/training/.clearml_env on the node with the
# CLEARML_API_HOST/WEB_HOST/FILES_HOST/API_ACCESS_KEY/API_SECRET_KEY exports).
if [ -f "$(dirname "$0")/.clearml_env" ]; then
    source "$(dirname "$0")/.clearml_env"
fi

# Run training
# ./run.sh 0,1 train_baseline_checkpoint.yaml &> log_baseline.txt
mkdir -p logs/
./run.sh 0,1 train_GOLF_mve_test.yaml &> logs/log_golf_mve_test.txt

