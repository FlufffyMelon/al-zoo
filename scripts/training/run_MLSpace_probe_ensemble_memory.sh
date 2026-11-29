#!/bin/bash
# MLSpace 1-GPU job body: measure peak GPU memory of the ensemble-of-heads model
# across (num_heads, batch_size) to explain the nabla-large baseline OOM.
#
# Diagnostic only -- trains nothing and writes no checkpoints. A single GPU is
# enough because the question is per-rank footprint, which DDP does not change.

set -e

cd "$(dirname "$(realpath "$0")")/../.."
REPO="$(pwd)"
mkdir -p scripts/training/logs/
exec > >(tee -a scripts/training/logs/log_probe_ensemble_memory.txt) 2>&1
echo "=== probe start $(date -u) on $(hostname) ==="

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

conda activate golf_env
echo "[step] conda activate golf_env OK ; python=$(which python)"

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$REPO:$PYTHONPATH

python scripts/utils/probe_ensemble_memory.py \
    --heads 1 2 3 5 \
    --batch-sizes 4 8 16 32 \
    --steps 3

echo "[step] probe exited with code $?"
