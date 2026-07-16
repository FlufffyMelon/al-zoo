#!/bin/bash
# exp11 — STRONG-DATA CONTROL. Zero code change: pinned to ar-base, the exact
# round-2 strong-data regime (buffer1.0 / epc20 / base20k) with no per-exp lever.
# Purpose: the in-harness anchor that round-2 (exp06-10) was missing, so those
# deltas and all round-3 data-scaling runs can be interpreted against a real
# same-harness baseline (legacy exp18=92.12 was a different harness).
set -e
export AR_EXP_ID=exp11
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=20000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
