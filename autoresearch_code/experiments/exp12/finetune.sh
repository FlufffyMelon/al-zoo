#!/bin/bash
# exp12 — base_samples 20k -> 40k (data-quantity scaling). Zero code change: pinned
# to ar-base, strong-data regime with more base/pretraining data mixed into each
# cycle. Tests the one axis that has moved DFT success across 2 rounds; legacy env
# sweep showed base_samples never saturates (base50k=92.82 was best).
set -e
export AR_EXP_ID=exp12
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=40000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
