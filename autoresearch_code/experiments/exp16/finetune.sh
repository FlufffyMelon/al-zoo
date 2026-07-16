#!/bin/bash
# exp16 — REPLICATE of the strong-data control (exp11): identical config, base20k /
# epc20 / buffer1.0, pinned to ar-base. Purpose: measure training run-to-run noise.
# seed_everything(42) is fixed but cudnn.deterministic/use_deterministic_algorithms
# are OFF, so GPU scatter/segment reductions make each run diverge slightly. |exp16 -
# exp11| = the never-measured pipeline noise that tells us whether the round-3
# base_samples trend (20k/40k/50k = 91.87/92.06/92.43, all <1sigma) is real or noise.
set -e
export AR_EXP_ID=exp16
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=20000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
