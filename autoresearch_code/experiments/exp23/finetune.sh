#!/bin/bash
# exp23 — replay:base = 15:1 at FIXED total 40k/epoch. env2.5k + buffer37.5k (pct15.0).
# Base is now a thin 2.5k anti-overfit seasoning; the 9898-conf buffer is oversampled
# ~3.8x. Tests whether pushing further toward pure replay still helps or starts to
# overfit the selected set. Same total as anchor exp16. env-only, pinned to ar-base.
set -e
export AR_EXP_ID=exp23
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=15.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=2500
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
