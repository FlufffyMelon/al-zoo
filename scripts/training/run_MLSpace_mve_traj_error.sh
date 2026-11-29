#!/bin/bash
# MLSpace 1-GPU job: per-conformation sigma_F and TRUE force error of the classic
# (force-head) MVE along the DFT reference trajectories in test_trajectories.lmdb,
# kept with trajectory id and step (scripts/utils/mve_traj_error_dump.py).
#
# Pre-test for delta-sigma acquisition (sigma_t - sigma_0): does the change of
# sigma along a trajectory track the change of the true error? Two checkpoints:
# the MVE baseline the AL run starts from, and that run's final model.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_mve_traj_error.txt) 2>&1
echo "=== MVE traj error dump start $(date -u) on $(hostname) ==="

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


OUT="$REPO/results/mve_traj_error"
python "$REPO/scripts/utils/mve_traj_error_dump.py" \
    --model-config "$REPO/configs/model/dimenetplusplus_mve.yaml" \
    --db "$REPO/data/test_trajectories.lmdb" \
    --batch-size 64 \
    --output-dir "$OUT" \
    --checkpoint "mve_baseline=$REPO/checkpoints/dimenet-baseline-mve/full_cp_epoch_500_nnp" \
    --checkpoint "mve_al_final=$REPO/results/golf_mve_prod_buf1_bs100k_epc24_5k_2026_07_19_21_19_04_42/light_cp_epoch_240_nnp"

echo "=== MVE traj error dump done $(date -u) ==="
