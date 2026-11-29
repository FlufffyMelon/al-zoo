#!/bin/bash
# MLSpace binary job: DFT-eval the dual-head MVE prod5k run, FORCE-acquisition
# arm, at 1000 / 2000 / 3000 / 4000 / 5000 collected conformations. Each point is
# a separate standalone `evaluate` run over the full 2000-conf test set, writing
# its own metrics into results/mve_dual_force_eval5k/conf_<N>/. Paired with
# run_MLSpace_golf_mve_dual_energy_eval5k.sh, which owns conf=0.
#
# Conf -> checkpoint mapping (each AL cycle = 24 epochs = 500 confs; the light
# checkpoint saved after cycle k is light_cp_epoch_{24k}_nnp):
#   0    -> dimenet-baseline-mve-dual (load_baseline of BOTH arms)
#   1000 -> light_cp_epoch_48_nnp
#   2000 -> light_cp_epoch_96_nnp
#   3000 -> light_cp_epoch_144_nnp
#   4000 -> light_cp_epoch_192_nnp
#   5000 -> light_cp_epoch_240_nnp  (== full_cp_epoch_10_nnp, the final model)
#
# The energy and force arms start from the same dual-head baseline, so conf=0 is
# evaluated ONCE, by the energy job, into mve_dual_energy_eval5k/conf_0; the force
# job symlinks its conf_0 there so plot_eval5k.py finds it under both roots.
#
# Runs sequentially on GPU 0. Both jobs share the one DFT worker pool (redis
# <internal-ip>:6380); running them side by side overlaps one job's GPU
# optimization with the other's DFT wait.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
# Persist ALL output (incl. conda/pip prologue) so early failures are diagnosable
# even when the platform logs API is down.
mkdir -p logs/
exec > >(tee -a logs/log_golf_mve_dual_force_eval5k_full.txt) 2>&1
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
ARM=force
RUN_DIR=$REPO/results/golf_mve_dual_force_prod_buf1_bs100k_epc24_5k_2026_09_25_11_37_48_42

RESULTS=$REPO/results
EVAL_ROOT=$RESULTS/mve_dual_force_eval5k
mkdir -p "$EVAL_ROOT"

# conf=0 (the shared baseline) is evaluated by the energy job; point at it.
ln -sfn "$RESULTS/mve_dual_energy_eval5k/conf_0" "$EVAL_ROOT/conf_0"
echo "[step] linked conf_0 -> mve_dual_energy_eval5k/conf_0"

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
echo "[step] all ${#CKPTS[@]} checkpoints present"

# --- Run the evals sequentially on GPU 0 -------------------------------------
for i in "${!CONFS[@]}"; do
    conf="${CONFS[$i]}"
    ckpt="${CKPTS[$i]}"
    out="$EVAL_ROOT/conf_${conf}"
    mkdir -p "$out"
    echo "=== [eval $((i+1))/${#CONFS[@]}] conf=${conf} ckpt=${ckpt} -> ${out} ($(date -u)) ==="
    ./run.sh 0 evaluate_mve_dual_prod5k.yaml \
        checkpoint_path="$out" \
        "agent_path=[$ckpt]" \
        exp_name="golf_mve_dual_${ARM}_eval5k_conf${conf}" \
        &> "$out/eval.log"
    echo "[step] conf=${conf} eval exited with code $? ; summary:"
    # The evaluate() run prints a summary_metrics JSON block at the very end.
    tail -n 20 "$out/eval.log" | sed -n '/^{/,/^}/p' | tee "$out/summary_metrics.json"
done

# --- Aggregate the summaries into one file -----------------------------------
# conf_0 may still be running in the energy job when the force job gets here;
# re-run this block by hand afterwards if it shows (missing).
echo "=== all evals done, aggregating ($(date -u)) ==="
{
    for conf in 0 1000 2000 3000 4000 5000; do
        echo "----- conf=${conf} -----"
        cat "$EVAL_ROOT/conf_${conf}/summary_metrics.json" 2>/dev/null || echo "(missing)"
    done
} | tee "$EVAL_ROOT/ALL_SUMMARIES.txt"
echo "[step] wrote $EVAL_ROOT/ALL_SUMMARIES.txt"
