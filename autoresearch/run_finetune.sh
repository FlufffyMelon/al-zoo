#!/bin/bash
# Generic MLSpace binary for ONE autoresearch fine-tuning experiment.
# Per-experiment wrappers (experiments/<id>/finetune.sh) export the SIM_* env
# vars (hyperparameters + SIM_RUN_DIR + SIM_PROJECT_NAME + SIM_EXP_NAME) then
# `exec` this script.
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
    CONDA_BASE=$(conda info --base 2>/dev/null || echo "")
    if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    else
        echo "Error: Could not find conda installation" >&2
        exit 1
    fi
fi

conda activate golf_env
pip install clearml==1.16.5

# ClearML credentials (batch job has a different $HOME than the interactive
# session, so ~/clearml.conf is not found). Source an untracked env file if present.
if [ -f /home/jovyan/semenchuk/al-zoo/scripts/training/.clearml_env ]; then
    source /home/jovyan/semenchuk/al-zoo/scripts/training/.clearml_env
fi

# simulate_active_learning.py lives in scripts/training, so the repo root is not
# on sys.path automatically. Add it so `import GOLF` resolves.
export PYTHONPATH=/home/jovyan/semenchuk/al-zoo:$PYTHONPATH

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
NPROC=${SIM_NPROC:-2}

if [ -z "$SIM_RUN_DIR" ]; then
    echo "Error: SIM_RUN_DIR must be set by the per-experiment wrapper" >&2
    exit 1
fi
mkdir -p "$SIM_RUN_DIR"

torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" \
    /home/jovyan/semenchuk/al-zoo/scripts/training/simulate_active_learning.py \
    &> "$SIM_RUN_DIR/finetune.log"
