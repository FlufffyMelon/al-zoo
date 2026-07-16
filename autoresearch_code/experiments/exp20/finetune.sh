#!/bin/bash
# exp20 — base50k + epc 20 -> 30: the one stacking probe. One lever off the best run
# (exp13 base50k): train the richer dataset longer (300 vs 200 total epochs) to test
# whether base50k was undertrained at the fixed 200-epoch budget, or whether ~92.4 is a
# hard ceiling that more optimization can't break. Env-only, pinned to ar-base,
# buffer1.0. cpc stays 1000 -> 10 cycles x 30 epochs = 300 epochs.
set -e
export AR_EXP_ID=exp20
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=30
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=50000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
