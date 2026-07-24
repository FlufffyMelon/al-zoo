#!/bin/bash
# exp26 — replay:base = 159:1 at FIXED total 40k/epoch. env250 + buffer39.75k (pct159.0).
# Round-6 ratio-axis probe: extends the round-5 clean log-linear law (0.51pp/decade of
# ratio, R2=0.994) one step past 79:1. Buffer oversample stays ~4x (total fixed), so this
# isolates whether an even thinner base (250 confs) still holds. R5-line predicts ~92.60.
# env-only, pinned to ar-base.
set -e
export AR_EXP_ID=exp26
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=159.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=250
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
