#!/bin/bash
# MLSpace 2-GPU sweep: dual-head MVE (Gaussian NLL on BOTH energy and forces)
# across beta_nll, before committing to a full 500-epoch baseline.
#
# The idea under test: train one model with both variance heads, then pick the
# acquisition signal at inference. That makes the energy-vs-force signal
# comparison clean, because the potential is bit-identical between the two arms
# instead of being two separately trained models.
#
# What beta_nll is for here. With an NLL on both branches the balance between
# them is (energy_coef * sigma_F²)/(force_coef * sigma_E²) -- a ratio of two
# independently collapsing variances that nothing pins down. The tempting
# argument is that it self-normalises, since at the NLL optimum sigma² -> E[Δ²]
# and each branch gets scaled by its own error magnitude. Measured against that:
# on the single-NLL energy run the logged per-atom sigma_E² sat at 2.6e-9, i.e.
# a molecular sigma_E ~2.5e-4 against an energy_mae of 0.0023 -- an order of
# magnitude overconfident and still falling. So the premise is not satisfied and
# beta_nll stays a live knob, not a formality.
#
# DELIBERATELY 2 GPU, 30 epochs, batch 64: identical to
# run_MLSpace_beta_nll_sweep.sh so these numbers can be read straight against
# that sweep's (beta 0.0 -> force_mae 0.00745 / energy_mae 0.01335;
# 0.5 -> 0.00159 / 0.00262; 1.0 -> 0.00298 / 0.07520). Do not "upgrade" this to
# 4 GPU for speed -- the global batch would change and the comparison dies.
#
# beta 1.0 is kept even though it wrecked the energy in the single-NLL sweep:
# there the force branch was a plain L2 at coef 1.0, so only the energy lost its
# amplification. Here both branches are scaled the same way, which is a
# different regime, and it is the arm least likely to collapse sigma -- which
# matters, because here sigma IS the product, not a by-product.
#
# light_checkpoint_freq is 10 in the config, so each arm leaves an epoch-30
# checkpoint for a post-hoc calibration check (sigma vs actual error, per head).
# That check is the real acceptance test and is NOT done by this script.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_dual_nll_sweep_full.txt) 2>&1
echo "=== dual-NLL sweep start $(date -u) on $(hostname) ==="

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

export WANDB_MODE=offline

run_beta () {
    local beta="$1"
    local tag="$2"
    local code
    echo "=== [dual-nll] beta_nll=${beta} start $(date -u) ==="
    # The `if` keeps `set -e` from aborting on failure, so one diverging beta
    # still lets the rest of the sweep run and all verdicts land in one log.
    if ./run.sh 0,1 train_baseline_mve_dual_large.yaml \
        trainer.energy_loss.loss.beta_nll="$beta" \
        trainer.force_loss.loss.beta_nll="$beta" \
        max_epochs_num=30 \
        exp_name="dualnll_mve_${tag}" \
        &> "logs/log_dualnll_${tag}.txt"
    then
        code=0
    else
        code=$?
    fi
    echo "[step] DUAL BETA ${beta} exit code ${code}"
    echo "--- final eval metrics for beta_nll=${beta} ---"
    grep -A14 'Finished epoch' "logs/log_dualnll_${tag}.txt" | tail -16
}

# Which arms to run, as "beta:tag" pairs. Overridable so a single arm can be
# re-run after an infra kill without duplicating this script -- the 2026-09-16
# job was Terminated mid-b10 with b00 and b05 already banked.
for pair in ${DUAL_NLL_BETAS:-0.0:b00 0.5:b05 1.0:b10}; do
    run_beta "${pair%%:*}" "${pair##*:}"
done

echo "=== dual-NLL sweep done $(date -u) ==="
echo "--- comparison: force_mae / energy_mae / both variances by beta ---"
for tag in $(for pair in ${DUAL_NLL_BETAS:-0.0:b00 0.5:b05 1.0:b10}; do echo "${pair##*:}"; done); do
    echo "### ${tag}"
    grep -E '"eval/force_mae"|"eval/energy_mae"|"eval/energy_variance"|"eval/force_variance"' \
        "logs/log_dualnll_${tag}.txt" 2>/dev/null | tail -4
done
