#!/bin/bash
# MLSpace 1-GPU job: uncertainty profile of the dual-head MVE baseline along its
# OWN LBFGS optimisation trajectories.
#
# This is the check the static correlation cannot make. mve_sigma_correlation.py
# scores sigma against true error on a labelled test set; it says the estimator
# is intact but nothing about acquisition value. [llpr-forces] is the cautionary
# case: Spearman 0.691 on that same static set, then 0.15 pp in active learning
# against a ~0.4 pp noise floor, because sigma_F was flat along the model's own
# rollouts. Flat signal = nothing to rank.
#
# 2000 conformations x 200 steps, matching results/llpr_traj_uncertainty_full so
# the two are directly comparable. Also the sample size that matters: the first
# LLPR pass used 256 molecules and produced a percentile claim that collapsed at
# 8x the sample. Rare-event statements need thousands.
#
# No DFT here -- pure model rollout, so no redis and no worker pool.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_mve_dual_traj.txt) 2>&1
echo "=== traj job start $(date -u) on $(hostname) ==="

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
# Same PYTHONPATH the LLPR trajectory job exports. The script also bootstraps
# sys.path itself, so either mechanism alone is enough -- this one stays for
# consistency with run_MLSpace_llpr_traj_uncertainty.sh.
cd "$REPO"
export PYTHONPATH="$REPO:$REPO/scripts/utils:$PYTHONPATH"

python "$REPO/scripts/utils/mve_traj_uncertainty.py" \
    --checkpoint "$REPO/checkpoints/dimenet-baseline-mve-dual/full_cp_epoch_500_nnp" \
    --model-config "$REPO/configs/model/dimenetplusplus_mve_dual.yaml" \
    --db "$REPO/data/test_trajectories_initial.lmdb" \
    --output-dir "$REPO/results/mve_dual_traj_uncertainty" \
    --n-molecules 2000 \
    --batch-size 64 \
    --n-steps 200

echo "=== traj job done $(date -u) ==="
