#!/bin/bash
#
# MLSpace launcher for the MPTrj stress pretraining run at upstream's loss
# balance (configs/train_baseline_equiformer_v3_mve_stress_parity.yaml).
#
# Same run as run_MLSpace_baseline_equiformer_v3_mve_stress.sh in every respect
# except the loss weighting: energy per_atom_mae x20, force NLL x6 (the measured
# gradient-parity value, not a transcription of upstream's 20 -- see the trainer
# config), stress mae x5. The config it replaces weighted forces at 1/100th of
# the energy, and the Matbench-Discovery run of the checkpoint that produced
# scores F1 0.427 / MAE 0.204 eV/atom against 0.795 / 0.042 for upstream's plain
# EquiformerV3 of the same architecture.
#
# Warm-starting matters more here than for the config this replaces: the stress
# coefficient drops from 1e4-on-MSE (85% of the total loss) to 5-on-MAE (4% of
# the energy gradient), which is right for a `stress_block` that is already
# trained and too little for one starting from random. Point LOAD_BASELINE at
# the epoch-70 stress checkpoint, not the stress-free one.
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

# Warm-start. Prefer the epoch-70 stress checkpoint, whose `stress_block` is
# already trained -- all 445 tensors load. The stress-free baseline also works
# (435/445, the 10 stress tensors stay at their initialisation) but see the note
# above about the stress coefficient being too small to train a fresh head.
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
# For the controlled comparison against the old balance, run
# train_baseline_equiformer_v3_mve_stress.yaml warm-started from the same
# checkpoint: the two configs differ in exactly seven keys, all of them loss
# weighting, and nothing else.
mkdir -p logs/
./run.sh "${GPUS:-0,1,2,3}" train_baseline_equiformer_v3_mve_stress_parity.yaml \
    "${OVERRIDES[@]}" \
    &> logs/log_baseline_equiformer_v3_mve_stress_parity.txt
