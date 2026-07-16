#!/bin/bash
# exp25 — replay:base = 79:1 at FIXED total 40k/epoch. env0.5k + buffer39.5k (pct79.0).
# The extreme point: base is a 500-conf trace, training is almost entirely the
# oversampled (~4x) 9898-conf selected buffer. Marks where the composition axis
# saturates / whether removing nearly all base finally hurts. Same total as anchor
# exp16. env-only, pinned to ar-base.
set -e
export AR_EXP_ID=exp25
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=79.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=500
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
