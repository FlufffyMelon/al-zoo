#!/usr/bin/bash

set -e  # Exit immediately if a command fails

# Activate the conda environment (assumes conda is on PATH).
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate golf_env
wandb offline
# wandb login "${WANDB_API_KEY:?set WANDB_API_KEY; API keys are not committed}"

SCRIPT_DIR=$(dirname "$(realpath "$0")")

export HYDRA_FULL_ERROR=1
$SCRIPT_DIR/run.sh 0,1 MLSpace_train_baseline.yaml seed=123456
