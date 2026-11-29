#!/bin/bash
# MLSpace binary job: DFT-eval the ensemble-of-heads prod5k run at 6 points on the
# active-learning curve -- 0 / 1000 / 2000 / 3000 / 4000 / 5000 collected
# conformations. Each point is a separate standalone `evaluate` run over the full
# 2000-conf test set, writing its own metrics into
# results/ensemble_heads_eval5k/conf_<N>/.
#
# Conf -> checkpoint mapping (each AL cycle = 24 epochs = 500 confs; the light
# checkpoint saved after cycle k is light_cp_epoch_{24k}_nnp):
#   0    -> the ensemble-of-heads nabla-large baseline (load_baseline of the run)
#   1000 -> light_cp_epoch_48_nnp
#   2000 -> light_cp_epoch_96_nnp
#   3000 -> light_cp_epoch_144_nnp
#   4000 -> light_cp_epoch_192_nnp
#   5000 -> light_cp_epoch_240_nnp  (== full_cp_epoch_10_nnp, the final model)
#
# conf=0 is the method's OWN baseline, not the plain DimeNet++ one: the heads are
# randomly initialised and the training objective is Gaussian NLL, so the plain
# checkpoint is not the zero point of this curve. (LLPR differs -- it is post-hoc
# and genuinely starts from the plain baseline.)
#
# Runs sequentially on GPU 0. All six share the one DFT worker pool, which
# serializes DFT regardless of GPU count, so a single GPU is enough. Wall-clock is
# dominated by ~6 x 2000 = 12000 DFT calls.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
# Persist ALL output (incl. conda/pip prologue) so early failures are diagnosable
# even when the platform logs API is down.
mkdir -p logs/
exec > >(tee -a logs/log_golf_ensemble_heads_eval5k_full.txt) 2>&1
echo "=== eval job start $(date -u) on $(hostname) ==="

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
echo "[step] conda sourced OK"

conda activate golf_env
echo "[step] conda activate golf_env OK ; python=$(which python)"
pip install wandb
echo "[step] pip install wandb OK"

# wandb fully offline (no internet on the cluster).
export WANDB_MODE=offline

# --- Checkpoints under evaluation --------------------------------------------
BASELINE=$REPO/checkpoints/dimenet-baseline-ensemble-of-heads/full_cp_epoch_500_nnp
RUN_DIR=$REPO/results/golf_ensemble_heads_prod_buf1_bs100k_epc24_5k_2026_09_08_15_03_29_42

EVAL_ROOT=$REPO/results/ensemble_heads_eval5k
mkdir -p "$EVAL_ROOT"

# conf-count : absolute checkpoint path (order = eval order)
CONFS=(0 1000 2000 3000 4000 5000)
CKPTS=(
    "$BASELINE"
    "$RUN_DIR/light_cp_epoch_48_nnp"
    "$RUN_DIR/light_cp_epoch_96_nnp"
    "$RUN_DIR/light_cp_epoch_144_nnp"
    "$RUN_DIR/light_cp_epoch_192_nnp"
    "$RUN_DIR/light_cp_epoch_240_nnp"
)

# Fail fast if any checkpoint is missing before burning DFT time.
for ckpt in "${CKPTS[@]}"; do
    if [ ! -f "$ckpt" ]; then
        echo "ERROR: checkpoint not found: $ckpt" >&2
        exit 1
    fi
done
echo "[step] all 6 checkpoints present"

# --- Run the six evals sequentially on GPU 0 ---------------------------------
for i in "${!CONFS[@]}"; do
    conf="${CONFS[$i]}"
    ckpt="${CKPTS[$i]}"
    out="$EVAL_ROOT/conf_${conf}"
    mkdir -p "$out"
    echo "=== [eval $((i+1))/6] conf=${conf} ckpt=${ckpt} -> ${out} ($(date -u)) ==="
    ./run.sh 0 evaluate_ensemble_heads_prod5k.yaml \
        checkpoint_path="$out" \
        "agent_path=[$ckpt]" \
        exp_name="golf_ensemble_heads_eval5k_conf${conf}" \
        &> "$out/eval.log"
    echo "[step] conf=${conf} eval exited with code $? ; summary:"
    # The evaluate() run prints a summary_metrics JSON block at the very end.
    tail -n 20 "$out/eval.log" | sed -n '/^{/,/^}/p' | tee "$out/summary_metrics.json"
done

# --- Aggregate the six summaries into one file -------------------------------
echo "=== all evals done, aggregating ($(date -u)) ==="
{
    for conf in "${CONFS[@]}"; do
        echo "----- conf=${conf} -----"
        cat "$EVAL_ROOT/conf_${conf}/summary_metrics.json" 2>/dev/null || echo "(missing)"
    done
} | tee "$EVAL_ROOT/ALL_SUMMARIES.txt"
echo "[step] wrote $EVAL_ROOT/ALL_SUMMARIES.txt"
