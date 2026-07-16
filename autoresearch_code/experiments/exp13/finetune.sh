#!/bin/bash
# exp13 — base_samples 20k -> 50k (data-quantity scaling, top of the curve). Zero
# code change: pinned to ar-base, strong-data regime. Matches legacy env-sweep best
# (exp28 base50k=92.82, though different harness). With exp11(20k)+exp12(40k) this
# maps the base_samples response in-harness.
set -e
export AR_EXP_ID=exp13
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=50000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
