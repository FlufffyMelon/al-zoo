#!/bin/bash
# MLSpace 1-GPU job body: smoke test of the FORCE branch of the LLPR *active
# learning* stack — _llpr_recompute(branch=forces), LLPRForceOracle, and the
# per-oracle-call cost that sets the slowdown of the production AL run.
# (run_MLSpace_llpr_force_smoke.sh covers the model algebra instead.)
#
# Needs a GPU but no DFT server.
# Submit with scripts/utils/mlspace_submit.py — do NOT run this .sh directly.
set -e

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
OUT="$REPO/results/llpr_force_al_smoke"

mkdir -p "$OUT"
exec > >(tee -a "$OUT/job_full.log") 2>&1
echo "=== LLPR force AL smoke start $(date -u) on $(hostname) ==="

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
export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0

python scripts/utils/llpr_smoke_test.py --config train_GOLF_llpr_force_prod5k --timing-chunks 10,25,50,0

echo "=== LLPR force AL smoke done $(date -u) ==="
