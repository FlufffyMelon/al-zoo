#!/bin/bash
# MLSpace binary job: DFT-eval the random-acquisition MVE, UNIFORM step profile (alpha=0) run
# (same starting checkpoint as the MVE run) at 1000 /
# 2000 / 3000 / 4000 / 5000 collected conformations, into
# results/random_uniform_mve_eval5k/conf_<N>/. Same checkpoint mapping as
# run_MLSpace_golf_mve_eval5k.sh (cycle k -> light_cp_epoch_{24k}_nnp).
#
# conf=0 is NOT re-evaluated: it is the MVE baseline, the very checkpoint already
# scored in results/mve_eval5k/conf_0, and evaluation is deterministic in the
# checkpoint, so it would only burn 2000 DFT calls. conf_0 is a symlink to it.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
# Persist ALL output (incl. conda/pip prologue) so early failures are diagnosable
# even when the platform logs API is down.
mkdir -p logs/
exec > >(tee -a logs/log_golf_random_uniform_mve_eval5k_full.txt) 2>&1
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
RUN_DIR=$REPO/results/golf_random_uniform_mve_prod_buf1_bs100k_epc24_5k_2026_10_13_07_45_41_43

EVAL_ROOT=$REPO/results/random_uniform_mve_eval5k
mkdir -p "$EVAL_ROOT"
ln -sfn ../mve_eval5k/conf_0 "$EVAL_ROOT/conf_0"

# conf-count : absolute checkpoint path (order = eval order)
CONFS=(1000 2000 3000 4000 5000)
CKPTS=(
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
echo "[step] all 5 checkpoints present"

# Heartbeat on stdout: MLSpace deletes a job whose stdout is silent for ~2 h, and
# with several evals sharing the DFT pool one conformation point can take longer.
( while true; do sleep 600; echo "[heartbeat] $(date -u)"; done ) &
HEARTBEAT_PID=$!
trap 'kill $HEARTBEAT_PID 2>/dev/null' EXIT

# --- Run the five evals sequentially on GPU 0 ---------------------------------
for i in "${!CONFS[@]}"; do
    conf="${CONFS[$i]}"
    ckpt="${CKPTS[$i]}"
    out="$EVAL_ROOT/conf_${conf}"
    mkdir -p "$out"
    echo "=== [eval $((i+1))/5] conf=${conf} ckpt=${ckpt} -> ${out} ($(date -u)) ==="
    ./run.sh 0 evaluate_mve_prod5k.yaml \
        checkpoint_path="$out" \
        "agent_path=[$ckpt]" \
        exp_name="golf_random_uniform_mve_eval5k_conf${conf}" \
        &> "$out/eval.log"
    echo "[step] conf=${conf} eval exited with code $? ; summary:"
    # The evaluate() run prints a summary_metrics JSON block at the very end.
    tail -n 20 "$out/eval.log" | sed -n '/^{/,/^}/p' | tee "$out/summary_metrics.json"
done

# --- Aggregate the summaries (conf_0 via the symlink) into one file ---------
echo "=== all evals done, aggregating ($(date -u)) ==="
{
    for conf in 0 "${CONFS[@]}"; do
        echo "----- conf=${conf} -----"
        cat "$EVAL_ROOT/conf_${conf}/summary_metrics.json" 2>/dev/null || echo "(missing)"
    done
} | tee "$EVAL_ROOT/ALL_SUMMARIES.txt"
echo "[step] wrote $EVAL_ROOT/ALL_SUMMARIES.txt"
