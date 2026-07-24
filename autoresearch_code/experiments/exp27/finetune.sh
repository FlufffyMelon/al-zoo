#!/bin/bash
# exp27 — replay:base = 319:1 at FIXED total 40k/epoch. env125 + buffer39.875k (pct319.0).
# Round-6 ratio-axis probe, next step past exp26. Base down to a 125-conf trace; buffer
# oversample still ~4x. Tests where (if) the log-linear ratio law finally breaks as base
# regularization vanishes. R5-line predicts ~92.75. env-only, pinned to ar-base.
set -e
export AR_EXP_ID=exp27
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=319.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=125
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
