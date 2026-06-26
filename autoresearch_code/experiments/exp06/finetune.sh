#!/bin/bash
# exp06 — buffer-vs-base loss weighting (Tier 4, data lever). Code change pinned to
# ar/exp06; SIM_BUFFER_LOSS_WEIGHT=2.0 upweights AL-collected (replay) samples in the
# DDPLoss reduction (normalized, so weight=1.0 is an exact no-op). Strong-data
# baseline (legacy exp18: buffer1.0 / epc20 / base20k, anchor success_pct 92.12).
set -e
export AR_EXP_ID=exp06
export AR_COMMIT=6ed9ea9f6903bcb23f026557a97d8fd137323ad6
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=20000
export SIM_BUFFER_LOSS_WEIGHT=2.0
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
