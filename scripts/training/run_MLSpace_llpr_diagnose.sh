#!/bin/bash
# MLSpace 1-GPU diagnostic job: dump LLPR last-layer features + predictions for
# the covariance / calibration / test splits so the uncertainty estimator can be
# debugged offline. Read-only w.r.t. checkpoints.
set -e

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
OUT="${LLPR_OUT:-$REPO/results/llpr_fit_eval}"
CKPT="${LLPR_CKPT:-$REPO/checkpoints/dimenet-baseline/full_cp_epoch_500_nnp}"
TRAIN_DB="${LLPR_TRAIN_DB:-$REPO/data/train_large_fn10.lmdb}"
TEST_DB="${LLPR_TEST_DB:-$REPO/data/test_trajectories_initial.lmdb}"

mkdir -p "$OUT"
exec > >(tee -a "$OUT/diagnose.log") 2>&1
echo "=== LLPR diagnose start $(date -u) on $(hostname) ==="

cd "$REPO"

if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    source "/opt/conda/etc/profile.d/conda.sh"
else
    CONDA_BASE=$(conda info --base 2>/dev/null || echo "")
    [ -n "$CONDA_BASE" ] && source "$CONDA_BASE/etc/profile.d/conda.sh"
fi
conda activate golf_env

export PYTHONPATH="$REPO:$REPO/scripts/utils:$PYTHONPATH"

python scripts/utils/llpr_diagnose.py \
    --checkpoint "$CKPT" \
    --train-db "$TRAIN_DB" \
    --test-db "$TEST_DB" \
    --output "$OUT/llpr_features.npz" \
    --n-cov 10000 --n-cal 10000

echo "=== LLPR diagnose done $(date -u) ==="
