#!/bin/bash
# exp09 — variance-prioritized replay (Tier 4.9 data lever). Code change pinned to
# ar/exp09; SIM_PRIORITIZED_REPLAY=true makes each epoch score the whole replay
# buffer with a model forward pass and sample it ~ predicted force variance. NOTE:
# the per-epoch model pass adds wall-clock vs the other round-2 runs. Strong-data
# baseline (legacy exp18: buffer1.0 / epc20 / base20k, anchor success_pct 92.12).
set -e
export AR_EXP_ID=exp09
export AR_COMMIT=d3421e24034de9e27239e86f310c48077794c00e
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=20000
export SIM_PRIORITIZED_REPLAY=true
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
