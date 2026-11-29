#!/bin/bash
# MLSpace 1-GPU job: does beta_nll damage sigma as an error-ranking signal?
#
# Runs scripts/utils/mve_sigma_correlation.py over the dual-NLL sweep's
# checkpoints and reports Spearman of each head against each true error.
#
# Scored at EPOCH 20, because that is the last epoch all three arms share: the
# sweep job was Terminated mid-beta-1.0 at epoch 23, so b10 has no epoch-30
# checkpoint. Epoch 30 is reported for the two arms that have it, as a check
# that the epoch-20 ordering is not an artefact of stopping early.
#
# test_trajectories.lmdb, not test_trajectories_initial.lmdb: the latter is the
# in-distribution set that made energy-LLPR look uncorrelated (rho 0.067) for
# reasons that had nothing to do with the estimator.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_sigma_correlation.txt) 2>&1
echo "=== sigma correlation start $(date -u) on $(hostname) ==="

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
RES=$REPO/results
B00=$RES/dualnll_mve_b00_2026_09_15_12_37_58_42
B05=$RES/dualnll_mve_b05_2026_09_15_21_24_45_42
B10=$RES/dualnll_mve_b10_2026_09_16_06_11_53_42

echo
echo "########## EPOCH 20 -- all three arms, directly comparable"
python $REPO/scripts/utils/mve_sigma_correlation.py \
    --model-config $REPO/configs/model/dimenetplusplus_mve_dual.yaml \
    --db $REPO/data/test_trajectories.lmdb \
    --max-samples 5000 \
    --batch-size 32 \
    --checkpoint "beta0.0=$B00/light_cp_epoch_20_nnp" \
    --checkpoint "beta0.5=$B05/light_cp_epoch_20_nnp" \
    --checkpoint "beta1.0=$B10/light_cp_epoch_20_nnp" \
    --output $RES/sigma_correlation_epoch20.json

echo
echo "########## EPOCH 30 -- only the two arms that finished"
python $REPO/scripts/utils/mve_sigma_correlation.py \
    --model-config $REPO/configs/model/dimenetplusplus_mve_dual.yaml \
    --db $REPO/data/test_trajectories.lmdb \
    --max-samples 5000 \
    --batch-size 32 \
    --checkpoint "beta0.0=$B00/light_cp_epoch_30_nnp" \
    --checkpoint "beta0.5=$B05/light_cp_epoch_30_nnp" \
    --output $RES/sigma_correlation_epoch30.json

echo "=== sigma correlation done $(date -u) ==="
