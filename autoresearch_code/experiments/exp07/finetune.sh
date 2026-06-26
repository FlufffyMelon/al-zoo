#!/bin/bash
# exp07 — NLLLossMVE forces variance floor 1e-8 -> 1e-4 (Tier 1.1 loss robustness).
# Code change pinned to ar/exp07. Strong-data baseline (legacy exp18: buffer1.0 /
# epc20 / base20k, anchor success_pct 92.12).
set -e
export AR_EXP_ID=exp07
export AR_COMMIT=e2a38247b9c123f9d528cddb7daa22c39c7a5a7b
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=20000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
