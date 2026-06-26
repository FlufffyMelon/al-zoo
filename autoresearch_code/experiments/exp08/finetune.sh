#!/bin/bash
# exp08 — Huberized NLLLossMVE force residual (delta=1.0, Tier 1.1 loss robustness).
# Baseline-faithful for residual<=delta; bounds outlier high-force gradients. Code
# change pinned to ar/exp08. Strong-data baseline (legacy exp18: buffer1.0 / epc20 /
# base20k, anchor success_pct 92.12).
set -e
export AR_EXP_ID=exp08
export AR_COMMIT=89d4bd86fe9184f8402020f7af94f064555ea735
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=20000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
