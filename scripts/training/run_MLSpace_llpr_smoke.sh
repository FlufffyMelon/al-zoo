#!/bin/bash
# MLSpace 1-GPU smoke test for the LLPR active-learning stack (no DFT server needed).
set -e
REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
OUT="$REPO/results/llpr_smoke"
mkdir -p "$OUT"
exec > >(tee "$OUT/smoke.log") 2>&1
echo "=== LLPR smoke start $(date -u) ==="
cd "$REPO"
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then source "$HOME/miniconda3/etc/profile.d/conda.sh";
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then source "/opt/conda/etc/profile.d/conda.sh"; fi
conda activate golf_env
export PYTHONPATH="$REPO:$PYTHONPATH"
export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0
python scripts/utils/llpr_smoke_test.py
echo "=== LLPR smoke done $(date -u) ==="
