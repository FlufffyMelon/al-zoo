#!/bin/bash
# exp24 — replay:base = 39:1 at FIXED total 40k/epoch. env1k + buffer39k (pct39.0).
# Near-pure replay: base is a 1k trace seasoning, the 9898-conf buffer oversampled ~3.9x.
# Probes the far end of the composition axis where base can barely regularize. Same total
# as anchor exp16. env-only, pinned to ar-base.
set -e
export AR_EXP_ID=exp24
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=39.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=1000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
