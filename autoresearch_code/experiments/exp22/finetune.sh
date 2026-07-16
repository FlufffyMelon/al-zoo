#!/bin/bash
# exp22 — replay:base = 7:1 at FIXED total 40k/epoch. env5k + buffer35k (pct7.0). One
# step more replay-heavy than exp21: base shrinks to 5k seasoning, the 9898-conf buffer
# is oversampled ~3.5x. Same total as anchor exp16 -> isolates composition. env-only,
# pinned to ar-base.
set -e
export AR_EXP_ID=exp22
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=7.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=5000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
