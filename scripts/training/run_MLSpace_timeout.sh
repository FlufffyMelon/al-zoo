#!/usr/bin/env bash
# run_with_timeout.sh – Activate env & run run.sh with a 300s hard limit,
# then kill entire process group, clean up GPU memory and retry without any time limit,
# displaying GPU state before and after cleanup.

set -e  # Exit immediately if any command fails

# 1) Activate conda environment
# Activate the conda environment (assumes conda is on PATH).
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate golf_env
# 2) Log into Weights & Biases
echo "Logging into W&B..."
wandb login "${WANDB_API_KEY:?set WANDB_API_KEY; API keys are not committed}"

# 3) Resolve script directory
SCRIPT_DIR=$(dirname "$(realpath "$0")")

# 4) Enable full Hydra error reports
export HYDRA_FULL_ERROR=1

# 5) Define time limit (seconds)
TIME_LIMIT=300

# --- First attempt under manual timeout with process-group kill ---
echo "Starting run.sh in a new session with a ${TIME_LIMIT}s limit..."
# Start run.sh in its own process group
setsid bash -c "exec \"$SCRIPT_DIR/run.sh\" 0,1 MLSpace_job_train_GOLF.yaml" &
PID=$!
PGID=$(ps -o pgid= $PID | tr -d ' ')

echo "Launched PID=$PID PGID=$PGID"

# Sleep, then kill group only
(sleep "$TIME_LIMIT" && \
  echo "TIME LIMIT reached: Killing PGID $PGID..." >&2 && \
  kill -KILL -"$PGID" >/dev/null 2>&1) &
WATCHER_PID=$!

# Wait for initial run to exit
wait "$PID" || true
echo "First run completed or killed. Cleaning up watcher (PID=$WATCHER_PID) and any leftover..."
kill "$WATCHER_PID" >/dev/null 2>&1 || true

# --- Display GPU state before cleanup ---
echo "GPU state before cleanup:"
nvidia-smi

# --- Cleanup residual processes and GPU memory ---
echo "Cleaning up orphan processes in PGID $PGID and CUDA memory..."
# Kill any remaining processes in the group (just in case)
kill -KILL -"$PGID" >/dev/null 2>&1 || true

# Python-level cleanup
echo "Performing Python GC and CUDA cache clear..."
python3 - << 'EOF'
import gc, torch
try:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    print("CUDA GPU memory cleaned.")
except Exception as e:
    print(f"Warning: CUDA cleanup error: {e}")
EOF

# --- Display GPU state after cleanup ---
echo "GPU state after cleanup:"
nvidia-smi

# --- Retry without any time limit ---
echo "Retrying run.sh without timeout..."
"$SCRIPT_DIR/run.sh" 0,1 MLSpace_job_train_GOLF.yaml
