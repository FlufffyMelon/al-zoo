#!/bin/bash
# exp30 — replay:base = 79:1 at total 200k/epoch. env2500 + buffer197.5k (pct79.0).
# Round-6 STACK EXTREME: champion ratio at the same total as base100k (exp19, 93.28).
# Separable 2D fit predicts ~94.25 (optimistic), but buffer oversample ~20x makes this the
# over-repetition stress test: a drop / rising divergence here means the fixed 9898-conf
# buffer, not quantity, is the ceiling. env-only, pinned to ar-base.
set -e
export AR_EXP_ID=exp30
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=79.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=2500
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
