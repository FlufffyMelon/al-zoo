#!/bin/bash
# exp14 — finer AL curriculum at matched compute. Zero code change: pinned to
# ar-base. cpc 1000->500 (9898-conf buffer -> 20 cycles instead of 10) with epc
# 20->10 so total epochs stay 200. Isolates "retrain more frequently as AL data
# arrives" from a training-length confound. Same buffer, same base20k, same budget.
set -e
export AR_EXP_ID=exp14
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=10
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=20000
export SIM_CONFORMATIONS_PER_CYCLE=500
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
