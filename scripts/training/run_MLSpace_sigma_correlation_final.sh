#!/bin/bash
# MLSpace 1-GPU job: Spearman(sigma, true error) for the FINISHED dual-NLL MVE
# baseline (epoch 500), with the force-only MVE baseline alongside as a yardstick.
#
# Without the yardstick a number like 0.7 is uninterpretable. The force-only MVE
# is the right comparison: same architecture and data, one head instead of two,
# and it is the model the dual one has to beat to be worth its extra head. Its
# sigma_E column is meaningless (no energy head -- the model emits zeros there),
# only its sigma_F row is a reference.
#
# The earlier numbers in results/sigma_correlation_epoch{20,30}.json came from
# 30-epoch sweep arms at 2 GPU; these are the converged 4-GPU model, so read them
# as the real answer rather than a trend point.
#
# test_trajectories.lmdb, not test_trajectories_initial.lmdb: the latter is the
# in-distribution set that made energy-LLPR look uncorrelated (rho 0.067) for
# reasons that had nothing to do with the estimator.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_sigma_correlation_final.txt) 2>&1
echo "=== final sigma correlation start $(date -u) on $(hostname) ==="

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
echo "[step] conda activate golf_env OK ; python=$(which python)"

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO:$REPO/scripts/utils:$PYTHONPATH"

echo
echo "########## dual-NLL MVE, epoch 500 (both heads)"
python "$REPO/scripts/utils/mve_sigma_correlation.py" \
    --model-config "$REPO/configs/model/dimenetplusplus_mve_dual.yaml" \
    --db "$REPO/data/test_trajectories.lmdb" \
    --max-samples 5000 \
    --batch-size 32 \
    --checkpoint "dual_ep500=$REPO/checkpoints/dimenet-baseline-mve-dual/full_cp_epoch_500_nnp" \
    --output "$REPO/results/sigma_correlation_final_dual.json"

echo
echo "########## force-only MVE baseline (yardstick; sigma_E column is meaningless)"
python "$REPO/scripts/utils/mve_sigma_correlation.py" \
    --model-config "$REPO/configs/model/dimenetplusplus_mve.yaml" \
    --db "$REPO/data/test_trajectories.lmdb" \
    --max-samples 5000 \
    --batch-size 32 \
    --checkpoint "mve_force_ep500=$REPO/checkpoints/dimenet-baseline-mve/full_cp_epoch_500_nnp" \
    --output "$REPO/results/sigma_correlation_final_mve_force.json"

echo "=== final sigma correlation done $(date -u) ==="
