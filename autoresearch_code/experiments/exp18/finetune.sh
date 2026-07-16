#!/bin/bash
# exp18 — base_samples 50k -> 80k: extend the data-quantity curve past the current
# best. Env-only, pinned to ar-base, strong-data regime (epc20 / buffer1.0). Tests
# whether the monotone base_samples trend (20k/40k/50k = 91.87/92.06/92.43) keeps
# climbing and whether it ever clears the +1sigma (>92.6) significance bar. base_samples
# is capped by the base-LMDB size (GOLF_dataset.py raises at init if exceeded).
set -e
export AR_EXP_ID=exp18
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=80000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
