#!/bin/bash
#
# MLSpace launcher for the MPTrj stress pretraining run -- the materials
# analogue of run_MLSpace_baseline_mve.sh, which trains the molecular MVE
# baseline in Hartree. This one trains EquiformerV3 MVE on MPTrj in eV with a
# stress term in the loss (configs/train_baseline_equiformer_v3_mve_stress.yaml).
#
# Why a separate script rather than an override on the molecular one: the two
# pipelines differ in units, dataset format, conda environment and GPU budget,
# and the failure mode when they are confused is a run that trains happily
# against numbers that are ~272x off.
#
# Overridable from the environment:
#   CONDA_ENV      conda env to activate (default golf_env)
#   LOAD_BASELINE  full_cp_epoch_*_nnp to warm-start from (default: from scratch)
#   GPUS           GPU ids (default 0,1,2,3)

set -e

cd /home/jovyan/semenchuk/al-zoo/scripts/training

# Find and source conda
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    source "/opt/conda/etc/profile.d/conda.sh"
else
    # Try to find conda in PATH
    CONDA_BASE=$(conda info --base 2>/dev/null || echo "")
    if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    else
        echo "Error: Could not find conda installation" >&2
        exit 1
    fi
fi

# Activate environment.
# The sibling scripts all use golf_env, so that is the default here too, but the
# materials path additionally needs fairchem and the equiformer_v3 package --
# on mladvanced4 those live in a separate `equiformer3` env. If golf_env on this
# machine does not have them, set CONDA_ENV to whichever one does.
conda activate "${CONDA_ENV:-golf_env}"

# wandb runs fully offline on the cluster (no internet; run creation currently
# returns 403 even where there is one). Run files are written to a local
# `wandb/` dir; sync later with `wandb sync wandb/offline-run-*`.
export WANDB_MODE=offline

# MPTrj cells vary in size by more than an order of magnitude, so the allocator
# otherwise fragments and OOMs on a large cell after hours of running fine. This
# is also why the config pins batch_size=2 and reaches an effective batch of 256
# through grad_accumulation_steps=32 rather than through a bigger batch.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Warm-start from the stress-free MPTrj baseline if one is given. That
# checkpoint has no `stress_block`, so its 10 tensors stay at their
# initialisation and everything else is loaded (435/445); the trainer's remap
# strips the `nnp.` prefix. Without it the whole model trains from scratch,
# which is a much longer run for no reason if a baseline exists.
OVERRIDES=()
if [ -n "${LOAD_BASELINE:-}" ]; then
    if [ ! -e "$LOAD_BASELINE" ]; then
        echo "Error: LOAD_BASELINE does not exist: $LOAD_BASELINE" >&2
        exit 1
    fi
    OVERRIDES+=("load_baseline=$LOAD_BASELINE")
    echo "Warm-starting from $LOAD_BASELINE"
else
    echo "No LOAD_BASELINE set -- training the trunk from scratch."
fi

# Run training.
# 4 GPUs is not arbitrary: the config's grad_accumulation_steps=32 is chosen so
# that 2 (batch) x 4 (gpus) x 32 reproduces upstream MPTrj's effective batch of
# 256. On a different GPU count, adjust grad_accumulation_steps to match.
#
# To isolate what the stress term does, run the same config with
# trainer.stress_loss_coef=0 -- that is the controlled comparison, not the
# stress-free baseline config, which also differs in using autograd forces.
mkdir -p logs/
./run.sh "${GPUS:-0,1,2,3}" train_baseline_equiformer_v3_mve_stress.yaml \
    "${OVERRIDES[@]}" \
    &> logs/log_baseline_equiformer_v3_mve_stress.txt
