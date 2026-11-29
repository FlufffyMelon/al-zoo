#!/bin/bash
# MLSpace 2-GPU sweep over the beta-NLL exponent for the MVE-energy baseline.
#
# Why: with the raw NLL (beta_nll=0) on the energy branch, force_mae plateaus at
# ~0.0043 against ~0.00036 for every other nabla-large baseline. The NLL's
# gradient w.r.t. the mean carries a 1/variance factor, and the logged
# eval/energy_variance collapses 4.6e-6 -> 2.6e-9 over training, so the energy
# branch's effective weight grows ~1000x while force_loss_coef stays at 1.0.
# clip_grad_norm_(1.0) is always active, so only the branch RATIO matters and
# the forces get squeezed out. beta_nll=1 cancels the 1/variance factor exactly.
#
# Three values run sequentially in one job rather than three parallel jobs: the
# two full energy baselines are still occupying 8 GPUs, and sequential keeps all
# three verdicts in one log with identical hardware and data order.
#
# 2 GPUs, not the baselines' 4, because that is the whole free workspace quota
# while those runs finish. Global batch is therefore 128 vs their 256 -- fine
# here, since all three betas share it and this only has to RANK them.
#
# 30 epochs is enough to rank: at that point the raw-NLL run was still at
# force_mae ~0.011 while the plain-L2 baselines are already near 1e-3, so if
# beta_nll frees the force branch the gap shows up well before convergence.
# This picks a beta; it does not produce a usable checkpoint.

set -e

cd "$(dirname "$(realpath "$0")")"
REPO="$(cd ../.. && pwd)"
mkdir -p logs/
exec > >(tee -a logs/log_beta_nll_sweep_full.txt) 2>&1
echo "=== beta-NLL sweep start $(date -u) on $(hostname) ==="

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
    echo "=== [beta-nll] beta_nll=${beta} start $(date -u) ==="
    # The `if` keeps `set -e` from aborting on failure, so one diverging beta
    # still lets the rest of the sweep run and all verdicts land in one log.
    if ./run.sh 0,1 train_baseline_mve_energy_large.yaml \
        trainer.energy_loss.loss.beta_nll="$beta" \
        max_epochs_num=30 \
        exp_name="betanll_mve_energy_${tag}" \
        &> "logs/log_betanll_${tag}.txt"
    then
        code=0
    else
        code=$?
    fi
    echo "[step] BETA ${beta} exit code ${code}"
    echo "--- final eval metrics for beta_nll=${beta} ---"
    grep -A14 'Finished epoch' "logs/log_betanll_${tag}.txt" | tail -16
}

run_beta 0.0 b00
run_beta 0.5 b05
run_beta 1.0 b10

echo "=== beta-NLL sweep done $(date -u) ==="
echo "--- force_mae by beta ---"
for tag in b00 b05 b10; do
    echo -n "${tag}: "
    grep '"eval/force_mae"' "logs/log_betanll_${tag}.txt" | tail -1
done
