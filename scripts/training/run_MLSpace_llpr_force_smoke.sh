#!/bin/bash
# MLSpace 1-GPU job body: algebra checks for the force branch of the LLPR head
# (feature Jacobian, covariance, sigma, alpha_F). Seconds to run; the point is
# that it needs a torch install, which the head node does not have.
#
# Submit with scripts/utils/mlspace_submit.py — do NOT run this .sh directly on
# the head node.
set -e

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
OUT="${LLPR_OUT:-$REPO/results/llpr_force_smoke}"

mkdir -p "$OUT"
exec > >(tee -a "$OUT/job_full.log") 2>&1
echo "=== LLPR force smoke start $(date -u) on $(hostname) ==="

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

python scripts/utils/llpr_force_smoke_test.py

echo "=== LLPR force smoke done $(date -u) ==="
