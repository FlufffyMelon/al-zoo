#!/bin/bash
# MLSpace 1-GPU job body: fit a post-hoc LLPR head onto the plain DimeNet++
# nabla-large baseline, calibrate on 10k train configs, and evaluate uncertainty
# quality (correlations + calibration) on the test set. All artifacts land in
# $OUT (under the shared results dir) so they survive the ephemeral node.
#
# Submit with scripts/utils/mlspace_submit.py — do NOT run this .sh directly on
# the head node (that only runs the workload locally, off-cluster).
set -e

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
OUT="${LLPR_OUT:-$REPO/results/llpr_fit_eval_v2}"
CKPT="${LLPR_CKPT:-$REPO/checkpoints/dimenet-baseline/full_cp_epoch_500_nnp}"
TRAIN_DB="${LLPR_TRAIN_DB:-$REPO/data/train_large_fn10.lmdb}"
TEST_DB="${LLPR_TEST_DB:-$REPO/data/test_trajectories_initial.lmdb}"
# Full optimisation trajectories: later steps drift out of the training
# distribution, which is the regime LLPR is actually meant to flag.
EXTRA_TEST_DB="${LLPR_EXTRA_TEST_DB:-$REPO/data/test_trajectories.lmdb}"
N_COV="${LLPR_N_COV:-10000}"
N_CAL="${LLPR_N_CAL:-10000}"
# energy | forces | both. The force branch costs K=50 backward passes per batch,
# so MAX_EVAL caps the trajectory set (115k structures) to a workable subsample.
TARGET="${LLPR_TARGET:-both}"
MAX_EVAL="${LLPR_MAX_EVAL:-0}"
JAC_CHUNK="${LLPR_JAC_CHUNK:-0}"
FORCE_E_WEIGHT="${LLPR_FORCE_E_WEIGHT:-0.0}"
ENERGY_F_WEIGHT="${LLPR_ENERGY_F_WEIGHT:-0.0}"
COV_BS="${LLPR_COV_BS:-64}"
EVAL_BS="${LLPR_EVAL_BS:-64}"

mkdir -p "$OUT"
# Mirror all output (incl. conda prologue) to a persistent shared log.
exec > >(tee -a "$OUT/job_full.log") 2>&1
echo "=== LLPR fit+eval start $(date -u) on $(hostname) ==="

cd "$REPO"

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
conda activate golf_env
echo "[step] conda activate golf_env OK ; python=$(which python)"

export PYTHONPATH="$REPO:$PYTHONPATH"

echo "[step] launching llpr_fit_eval.py"
python scripts/utils/llpr_fit_eval.py \
    --checkpoint "$CKPT" \
    --train-db "$TRAIN_DB" \
    --test-db "$TEST_DB" \
    --extra-test-db "$EXTRA_TEST_DB" \
    --output-dir "$OUT" \
    --n-covariance-samples "$N_COV" \
    --n-calibration-samples "$N_CAL" \
    --target "$TARGET" \
    --covariance-batch-size "$COV_BS" \
    --eval-batch-size "$EVAL_BS" \
    --max-eval-samples "$MAX_EVAL" \
    --jacobian-chunk-size "$JAC_CHUNK" \
    --force-energy-weight "$FORCE_E_WEIGHT" \
    --energy-force-weight "$ENERGY_F_WEIGHT" \
    --calibration-method squared_residuals

echo "=== LLPR fit+eval done $(date -u) ; artifacts in $OUT ==="
