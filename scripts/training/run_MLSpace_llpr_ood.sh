#!/bin/bash
# MLSpace 1-GPU probe: does LLPR sigma react to geometric distortion?
set -e
REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
OUT="${LLPR_OUT:-$REPO/results/llpr_fit_eval}"
CKPT="$REPO/checkpoints/dimenet-baseline/full_cp_epoch_500_nnp"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/ood_probe.log") 2>&1
echo "=== LLPR OOD probe start $(date -u) ==="
cd "$REPO"
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then source "$HOME/miniconda3/etc/profile.d/conda.sh";
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then source "/opt/conda/etc/profile.d/conda.sh"; fi
conda activate golf_env
export PYTHONPATH="$REPO:$REPO/scripts/utils:$PYTHONPATH"
python scripts/utils/llpr_ood_probe.py \
    --checkpoint "$CKPT" \
    --train-db "$REPO/data/train_large_fn10.lmdb" \
    --test-db "$REPO/data/test_trajectories_initial.lmdb" \
    --output "$OUT/llpr_ood.npz"
echo "=== LLPR OOD probe done $(date -u) ==="
