#!/bin/bash
# exp10 — robust Huber energy loss (2*Huber, delta=1e-2; MSE-faithful in the bulk,
# linear in the outlier-energy tail). Replaces MSE energy loss. Code change pinned to
# ar/exp10. Strong-data baseline (legacy exp18: buffer1.0 / epc20 / base20k, anchor
# success_pct 92.12).
set -e
export AR_EXP_ID=exp10
export AR_COMMIT=361d5decd3d90d11b6196291c12b848d5c5bd42c
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=20000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
