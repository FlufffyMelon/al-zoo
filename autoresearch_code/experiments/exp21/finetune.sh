#!/bin/bash
# exp21 — replay:base = 3:1 at FIXED total 40k/epoch. Composition axis: shift data
# away from base toward the actively-selected replay buffer. env10k + buffer30k (pct3.0)
# = 40k total, matched to the 1:1 anchor exp16 (base20k/pct1.0) so any delta is
# COMPOSITION not quantity. buffer has 9898 unique confs -> 30k draws oversample them
# ~3x (upweight), base10k stays as anti-overfit seasoning. env-only, pinned to ar-base.
set -e
export AR_EXP_ID=exp21
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=3.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=10000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
