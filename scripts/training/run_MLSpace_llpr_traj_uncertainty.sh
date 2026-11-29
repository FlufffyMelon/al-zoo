#!/bin/bash
# MLSpace 1-GPU job: sigma_F along NNP-driven optimisation trajectories.
#
# Uses the ALREADY calibrated LLPR head from results/llpr_force_fit_eval_v1 —
# nothing is refitted here. The point is to see how the force uncertainty
# behaves on geometries the model itself produces, which is what the AL loop
# sees, as opposed to the reference DFT trajectories scored by llpr_fit_eval.py.
#
# The horizon matches production: configs/env/optimization_env.yaml sets
# timelimit 200, so a shorter rollout would miss late instabilities.
#
# Submit with scripts/utils/mlspace_submit.py — do NOT run this .sh directly.
set -e

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
OUT="$REPO/results/llpr_traj_uncertainty_full"
CKPT="$REPO/results/llpr_force_fit_eval_v1/llpr_calibrated_nnp"
DB="$REPO/data/test_trajectories_initial.lmdb"

mkdir -p "$OUT"
exec > >(tee -a "$OUT/job_full.log") 2>&1
echo "=== LLPR trajectory uncertainty start $(date -u) on $(hostname) ==="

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

export PYTHONPATH="$REPO:$REPO/scripts/utils:$PYTHONPATH"

python scripts/utils/llpr_traj_uncertainty.py \
    --checkpoint "$CKPT" \
    --db "$DB" \
    --output-dir "$OUT" \
    --n-molecules 2000 \
    --batch-size 64 \
    --n-steps 200 \
    --jacobian-chunk-size 10

echo "=== LLPR trajectory uncertainty done $(date -u) ; artifacts in $OUT ==="
