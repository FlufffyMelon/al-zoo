#!/bin/bash
# Generic MLSpace binary for ONE code-level autoresearch fine-tune.
# The per-experiment wrapper (experiments/<id>/finetune.sh) exports:
#   AR_EXP_ID   experiment id (e.g. exp00)
#   AR_COMMIT   git commit hash to pin (the experiment's identity)
# and optionally any SIM_* hyperparameter overrides, then `exec`s this script.
#
# Isolation: clones the synced repo at AR_COMMIT into a dir OUTSIDE the synced
# tree and runs from there, so concurrent jobs and later mutagen syncs (when the
# laptop rolls back to ar-base for the next experiment) cannot disturb this run.
set -e

REPO=/home/jovyan/semenchuk/al-zoo
: "${AR_EXP_ID:?AR_EXP_ID must be set}"
: "${AR_COMMIT:?AR_COMMIT must be set}"

WT=/home/jovyan/semenchuk/ar_worktrees/$AR_EXP_ID
RUN_DIR=${AR_RUN_DIR:-/home/jovyan/semenchuk/ar_runs/$AR_EXP_ID}
mkdir -p "$(dirname "$WT")" "$RUN_DIR"

# Fresh, independent checkout pinned to the experiment's commit.
# --no-hardlinks => fully decoupled from the (mutagen-written) source .git.
rm -rf "$WT"
git clone --no-hardlinks --no-checkout "$REPO" "$WT"
git -C "$WT" checkout --detach "$AR_COMMIT"
echo "[run_finetune] $AR_EXP_ID pinned to $(git -C "$WT" rev-parse --short HEAD) in $WT"

cd "$WT/scripts/training"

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
# session). Source the untracked env file from the canonical repo if present.
if [ -f "$REPO/scripts/training/.clearml_env" ]; then
    source "$REPO/scripts/training/.clearml_env"
fi

# Run from the isolated checkout so `import GOLF` resolves to the pinned code.
export PYTHONPATH=$WT:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
NPROC=${SIM_NPROC:-2}

# Route outputs + experiment tracking to the run dir.
export SIM_RUN_DIR=$RUN_DIR
export SIM_PROJECT_NAME=${SIM_PROJECT_NAME:-golf-autoresearch-code}
export SIM_EXP_NAME=${SIM_EXP_NAME:-$AR_EXP_ID}

torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" \
    "$WT/scripts/training/simulate_active_learning.py" \
    &> "$RUN_DIR/finetune.log"
