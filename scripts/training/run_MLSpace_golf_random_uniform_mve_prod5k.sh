#!/bin/bash

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
# Capture ALL output (incl. conda/pip prologue) to a persistent shared file so
# early failures are diagnosable even when the platform logs API is down.
mkdir -p logs/
exec > >(tee -a logs/log_golf_random_uniform_mve_prod5k_full.txt) 2>&1
echo "=== job start $(date -u) on $(hostname) ==="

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
echo "[step] conda sourced OK"

# Activate environment
conda activate golf_env
echo "[step] conda activate golf_env OK ; python=$(which python)"
pip install wandb
echo "[step] pip install wandb OK"

# wandb runs fully offline on the cluster (no internet). Run files are written
# to a local `wandb/` dir; sync later with `wandb sync wandb/offline-run-*`.
export WANDB_MODE=offline

# Run training
mkdir -p logs/
echo "[step] launching run.sh -> train_GOLF_random_uniform_mve_prod5k.yaml"
# Heartbeat on the job's stdout. run.sh writes only to its own log file, so the
# job stdout goes silent after launch -- and since ~2026-10-09 MLSpace deletes a
# job whose stdout has been silent for ~2 h (every training job died 2h02m after
# start; eval jobs, which print each ~1.5 h, survived). The trap kills the loop on
# any exit so it can never keep a failed job alive.
( while true; do sleep 600; echo "[heartbeat] $(date -u) | $(grep -aoE 'Training Epochs \[[0-9-]+\]/240|Starting epoch [0-9]+/24|Collecting new conformations|Waiting for DFT data' logs/log_golf_random_uniform_mve_prod5k.txt 2>/dev/null | tail -1)"; done ) &
HEARTBEAT_PID=$!
trap 'kill $HEARTBEAT_PID 2>/dev/null' EXIT

./run.sh 0,1 train_GOLF_random_uniform_mve_prod5k.yaml &> logs/log_golf_random_uniform_mve_prod5k.txt
echo "[step] run.sh exited with code $?"
