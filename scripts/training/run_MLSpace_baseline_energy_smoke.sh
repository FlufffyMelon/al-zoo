#!/bin/bash
# MLSpace 1-GPU smoke test for the two ENERGY-dispersion baselines.
#
# Both configs move the uncertainty head from the forces to the energy, which
# changes tensor shapes on paths that have never run: the MVE energy NLL sums
# per-atom variances to a per-molecule variance, and the DE evidential head
# emits nu/alpha/beta shaped [num_molecules] instead of [num_atoms]. A shape or
# kwarg mistake there would only surface on the first training step, so run two
# epochs of each here before committing 4 GPUs for 500 epochs.
#
# Trains on the 2000-conformation TEST lmdb purely because it is small; this
# says nothing about model quality, it only proves the code paths execute.
# light_checkpoint_freq=1 so checkpoint saving is exercised too.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_baseline_energy_smoke_full.txt) 2>&1
echo "=== smoke job start $(date -u) on $(hostname) ==="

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
echo "[step] conda sourced OK"

conda activate golf_env
echo "[step] conda activate golf_env OK ; python=$(which python)"
pip install wandb
echo "[step] pip install wandb OK"

export WANDB_MODE=offline

SMALL_DB=$REPO/data/test_trajectories_initial.lmdb

run_smoke () {
    local cfg="$1"
    local tag="$2"
    local code
    echo "=== [smoke] $cfg ($(date -u)) ==="
    # The `if` keeps `set -e` from aborting on failure, so a broken first config
    # still lets the second one run and both verdicts land in one job.
    if ./run.sh 0 "$cfg" \
        db_path="$SMALL_DB" \
        max_epochs_num=2 \
        batch_size=8 \
        eval_batch_size=8 \
        light_checkpoint_freq=1 \
        exp_name="smoke_${tag}" \
        &> "logs/log_smoke_${tag}.txt"
    then
        code=0
    else
        code=$?
    fi
    echo "[step] SMOKE RESULT ${tag}: exit code ${code}"
    echo "--- last 25 lines of logs/log_smoke_${tag}.txt ---"
    tail -n 25 "logs/log_smoke_${tag}.txt"
}

run_smoke train_baseline_mve_energy_large.yaml mve_energy
run_smoke train_baseline_deep_evidential_energy_large.yaml deep_evidential_energy

echo "=== smoke job done $(date -u) ==="
