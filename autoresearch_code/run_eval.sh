#!/bin/bash
# Generic MLSpace binary for the DFT eval of ONE finished autoresearch experiment.
# The per-experiment wrapper (experiments/<id>/eval.sh) exports:
#   AR_EXP_ID    experiment id (e.g. exp00)
#   AR_COMMIT    same commit the finetune was pinned to (eval must load the
#                checkpoint with the matching code, e.g. if the model changed)
#   AR_AGENT_PATH path to the trained NNP checkpoint to evaluate
# and optionally AR_EXP_NAME / AR_CONF_NUMBER, then `exec`s this script.
#
# Runs from the SAME commit-pinned isolated checkout as the finetune, so an
# architecture change is loaded by the code that produced it.
set -e

REPO=/home/jovyan/semenchuk/al-zoo
: "${AR_EXP_ID:?AR_EXP_ID must be set}"
: "${AR_COMMIT:?AR_COMMIT must be set}"
: "${AR_AGENT_PATH:?AR_AGENT_PATH must be set}"

WT=/home/jovyan/semenchuk/ar_worktrees/$AR_EXP_ID
# Run outputs in-repo (gitignored + mutagen-excluded); see run_finetune.sh.
RUN_DIR=${AR_RUN_DIR:-$REPO/autoresearch_code/runs/$AR_EXP_ID}

# Reuse the finetune's checkout if still present; otherwise recreate it.
if [ ! -d "$WT/.git" ]; then
    mkdir -p "$(dirname "$WT")"
    git clone --no-hardlinks --no-checkout "$REPO" "$WT"
    git -C "$WT" checkout --detach "$AR_COMMIT"
fi
echo "[run_eval] $AR_EXP_ID pinned to $(git -C "$WT" rev-parse --short HEAD) in $WT"

cd "$WT/scripts/training"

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

# Logging: wandb OFFLINE (no internet on the cluster; ClearML quota exhausted).
# Backend choice is metric-neutral — it does not touch the eval computation.
export WANDB_MODE=offline
export WANDB_DIR=$RUN_DIR

export PYTHONPATH=$WT:$PYTHONPATH

# evaluate_mve.yaml derives metrics/results paths from ${checkpoint_path}, so
# pointing it at RUN_DIR isolates all eval artifacts there.
./run.sh ${AR_EVAL_GPU:-0} evaluate_mve.yaml \
    project_name=golf-autoresearch-code \
    exp_name="${AR_EXP_NAME:-${AR_EXP_ID}_eval}" \
    checkpoint_path="$RUN_DIR" \
    "agent_path=[$AR_AGENT_PATH]" \
    conf_number=${AR_CONF_NUMBER:--1} \
    &> "$RUN_DIR/eval.log"

# Parse the printed summary metrics into metrics.json for experiments.tsv.
python "$WT/autoresearch/parse_eval.py" \
    --log "$RUN_DIR/eval.log" \
    --out "$RUN_DIR/metrics.json" \
    --exp-id "$AR_EXP_ID" || true
