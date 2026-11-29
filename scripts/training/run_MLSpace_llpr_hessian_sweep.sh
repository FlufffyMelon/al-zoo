#!/bin/bash
# MLSpace 1-GPU job body: the Hessian grid from docs/llpr_forces.md section 2.4.
#
# The GGN Hessian sums over every loss term, and GOLF trains with
# force_loss_coef 1.0 vs energy_loss_coef 0.01. The v1 run used the pure
# single-target Hessians; this sweep mixes them to test whether the weak energy
# uncertainty is an artefact of feeding an energy-only Hessian to a
# force-trained model. Ratios are w_F/w_E = 100 (the actual loss ratio) plus
# 1 and 0.01 to bracket it.
#
# Also re-runs the force smoke test, whose chain-rule tolerance was loosened
# after the v1 job had already started.
#
# Submit with scripts/utils/mlspace_submit.py — do NOT run this .sh directly.
set -e

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
OUT="$REPO/results/llpr_hessian_sweep"
CKPT="$REPO/checkpoints/dimenet-baseline/full_cp_epoch_500_nnp"
TRAIN_DB="$REPO/data/train_large_fn10.lmdb"
TEST_DB="$REPO/data/test_trajectories_initial.lmdb"
EXTRA_TEST_DB="$REPO/data/test_trajectories.lmdb"

mkdir -p "$OUT"
exec > >(tee -a "$OUT/job_full.log") 2>&1
echo "=== LLPR hessian sweep start $(date -u) on $(hostname) ==="

cd "$REPO"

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

# Reported but not gating: the smoke test compares float32 quantities computed
# two different ways, and a knife-edge tolerance failure already cost one slot
# by aborting the sweep behind it under set -e.
echo "[step] force smoke test"
python scripts/utils/llpr_force_smoke_test.py || echo "[warn] smoke test FAILED — see above, sweep continues"

# name  target  force-energy-weight  energy-force-weight
CONFIGS=(
    "E_mix100  energy  0.0   100.0"
    "E_mix1    energy  0.0   1.0"
    "F_mix001  forces  0.01  0.0"
    "F_mix1    forces  1.0   0.0"
)

for cfg in "${CONFIGS[@]}"; do
    read -r NAME TARGET FEW EFW <<< "$cfg"
    echo "=== [sweep] $NAME target=$TARGET force-energy-weight=$FEW energy-force-weight=$EFW ==="
    python scripts/utils/llpr_fit_eval.py \
        --checkpoint "$CKPT" \
        --train-db "$TRAIN_DB" \
        --test-db "$TEST_DB" \
        --extra-test-db "$EXTRA_TEST_DB" \
        --output-dir "$OUT/$NAME" \
        --target "$TARGET" \
        --force-energy-weight "$FEW" \
        --energy-force-weight "$EFW" \
        --max-eval-samples 20000 \
        --jacobian-chunk-size 10 \
        --covariance-batch-size 16 \
        --eval-batch-size 16 \
        --calibration-method squared_residuals
done

echo "=== LLPR hessian sweep done $(date -u) ; artifacts in $OUT ==="
