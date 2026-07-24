#!/bin/bash
# exp28 — replay:base = 15:1 at total 100k/epoch. env6250 + buffer93.75k (pct15.0).
# Round-6 EFFICIENCY PROOF: moderate ratio at HALF the total of base100k (exp19, 200k).
# Separable 2D fit predicts ~93.25 ~= base100k's 93.28 -> same success at half the data.
# Buffer oversample ~9.5x. env-only, pinned to ar-base.
set -e
export AR_EXP_ID=exp28
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=15.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=6250
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
