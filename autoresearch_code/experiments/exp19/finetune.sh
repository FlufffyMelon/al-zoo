#!/bin/bash
# exp19 — base_samples 50k -> 100k: top of the data-quantity curve / saturation test.
# Env-only, pinned to ar-base, strong-data regime (epc20 / buffer1.0). With exp18
# (80k) this shows whether the data axis is still climbing at 100k or has flattened
# into a ceiling. Longest run of the round (~5x the control's env samples per epoch).
# base_samples is capped by the base-LMDB size (GOLF_dataset.py raises at init).
set -e
export AR_EXP_ID=exp19
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=100000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
