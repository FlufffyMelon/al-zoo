#!/bin/bash
# exp29 — replay:base = 79:1 at total 100k/epoch. env1250 + buffer98.75k (pct79.0).
# Round-6 STACK test: champion ratio (79:1) combined with 2.5x the total of exp25 (40k).
# Separable 2D fit predicts ~93.6 -> would BEAT the current best 93.28. Buffer oversample
# ~10x is the risk (fit has no over-repetition term). env-only, pinned to ar-base.
set -e
export AR_EXP_ID=exp29
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=79.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=1250
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
