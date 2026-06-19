#!/bin/bash
# Generic MLSpace binary for the DFT evaluation of ONE finished experiment.
# Per-experiment wrappers (experiments/<id>/eval.sh) export AR_EXP_ID,
# AR_EXP_NAME, AR_RUN_DIR, AR_AGENT_PATH then `exec` this script.
# Reuses the existing evaluate_mve.yaml config via Hydra CLI overrides; routes
# logging to the separate ClearML project "golf-autoresearch" and writes all
# eval artifacts under the experiment's run dir.
set -e

cd /home/jovyan/semenchuk/al-zoo/scripts/training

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

if [ -f /home/jovyan/semenchuk/al-zoo/scripts/training/.clearml_env ]; then
    source /home/jovyan/semenchuk/al-zoo/scripts/training/.clearml_env
fi

if [ -z "$AR_RUN_DIR" ] || [ -z "$AR_AGENT_PATH" ]; then
    echo "Error: AR_RUN_DIR and AR_AGENT_PATH must be set by the per-experiment wrapper" >&2
    exit 1
fi

# evaluate_mve.yaml derives evaluation_metrics_path / results_db_path /
# evaluation_config_path from ${checkpoint_path}, so pointing checkpoint_path at
# the experiment run dir isolates all eval artifacts there.
./run.sh ${AR_EVAL_GPU:-0} evaluate_mve.yaml \
    project_name=golf-autoresearch \
    exp_name="${AR_EXP_NAME:-ar_eval}" \
    checkpoint_path="$AR_RUN_DIR" \
    "agent_path=[$AR_AGENT_PATH]" \
    conf_number=${AR_CONF_NUMBER:--1} \
    &> "$AR_RUN_DIR/eval.log"

# Parse the printed summary metrics into metrics.json for the autoresearch table.
python /home/jovyan/semenchuk/al-zoo/autoresearch/parse_eval.py \
    --log "$AR_RUN_DIR/eval.log" \
    --out "$AR_RUN_DIR/metrics.json" \
    --exp-id "${AR_EXP_ID:-unknown}" || true
