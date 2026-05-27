#!/bin/bash

set -e

cd /home/jovyan/semenchuk/GOLF-pyg/scripts/training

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
conda install geometric -c conda-forge

mkdir -p logs

# Run training
# ./run.sh 0 evaluate_neural.yaml &> logs/log_baseline_large_eval.txt
# ./run.sh 0 evaluate_mve.yaml &> logs/log_baseline_mve_large_eval.txt
./run.sh 0 evaluate_deep_evidential.yaml &> logs/log_baseline_deep_evidential_large_eval.txt
