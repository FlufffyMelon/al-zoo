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

# simulate_active_learning.py lives in scripts/training, so (unlike run.py at the
# repo root) the repo root is not on sys.path automatically. Add it so `import GOLF`
# resolves regardless of torchrun's cwd.
export PYTHONPATH=/home/jovyan/semenchuk/al-zoo:$PYTHONPATH

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
NPROC=${SIM_NPROC:-2}
mkdir -p logs/
torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" \
    /home/jovyan/semenchuk/al-zoo/scripts/training/simulate_active_learning.py \
    &> logs/log_simulate.txt
