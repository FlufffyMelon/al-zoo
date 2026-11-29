#!/bin/bash
# MLSpace 4-GPU job: nabla-large baseline for the ENERGY-evidential DE model.
#
# Counterpart of run_MLSpace_baseline_deep_evidential.sh. The NIG likelihood is
# unchanged; what changes is what it describes. evidential_target=energy feeds
# the nu/alpha/beta heads the per-molecule SUM of the atom embeddings -- the
# same pooling the backbone uses to produce the energy -- so the evidential
# parameters come out per molecule and are fitted against the scalar energy
# residual instead of the 3D force residual.
#
# 500 epochs from scratch, unlike the force-evidential baseline which ran 250
# and then resumed, so this matches the MVE baselines' budget.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_baseline_deep_evidential_energy_full.txt) 2>&1
echo "=== job start $(date -u) on $(hostname) ==="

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

# No internet on the cluster; sync later with `wandb sync wandb/offline-run-*`.
export WANDB_MODE=offline

echo "[step] launching run.sh -> train_baseline_deep_evidential_energy_large.yaml"
./run.sh 0,1,2,3 train_baseline_deep_evidential_energy_large.yaml &> logs/log_baseline_deep_evidential_energy.txt
echo "[step] run.sh exited with code $?"
