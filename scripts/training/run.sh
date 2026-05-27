#!/bin/bash
# Runs distributed training using torchrun with Hydra configuration via run.py.
#
# Usage:
#   ./run.sh GPU_IDS [--ensemble|-e] CONFIG_NAME [hydra overrides]
# Examples:
#   ./run.sh 0,1,2,3 train_baseline.yaml
#   ./run.sh 0,1,2,3 train_baseline.yaml optimizer.lr=0.001
#   ./run.sh 0,1,2,3 --ensemble train_GOLF_ensemble.yaml

set -e
set -x

CUDA_IDS=${1:?Usage: $0 GPU_IDS [--ensemble|-e] CONFIG_NAME [hydra overrides]}
shift

ENSEMBLE_MODE=false
if [[ "$1" == -e || "$1" == --ensemble ]]; then
    ENSEMBLE_MODE=true
    shift
fi

CONFIG_NAME=${1:?CONFIG_NAME not provided}
shift

IFS=',' read -ra GPU_ARRAY <<< "$CUDA_IDS"
NUM_GPUS=${#GPU_ARRAY[@]}
export CUDA_VISIBLE_DEVICES=$CUDA_IDS

SCRIPT_DIR=$(dirname "$(realpath "$0")")
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../../")

NPROC_PER_NODE=$($ENSEMBLE_MODE && echo 1 || echo $NUM_GPUS)

torchrun \
    --nnodes=1 \
    --nproc_per_node="$NPROC_PER_NODE" \
    "$PROJECT_ROOT/run.py" \
    --config-name "$CONFIG_NAME" \
    "$@"
