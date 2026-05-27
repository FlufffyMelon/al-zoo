#!/usr/bin/bash

set -e  # Exit immediately if a command fails

source /home/user/miniconda3/bin/activate golf_env

wandb offline
# wandb login 14cf2f9f0509145e11304c3935b5427d894b12f3

SCRIPT_DIR=$(dirname "$(realpath "$0")")

export HYDRA_FULL_ERROR=1
$SCRIPT_DIR/run.sh 0,1 MLSpace_train_baseline.yaml seed=123456
