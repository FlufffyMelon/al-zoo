#!/bin/bash
# exp17 — REPLICATE of the nominal-best base50k run (exp13): identical config, base50k
# / epc20 / buffer1.0, pinned to ar-base. Tests whether 92.43 reproduces or was a
# lucky draw. With exp16 (control replicate) this pins the noise floor at both ends of
# the data curve so the 20k-vs-50k gap can finally be called real or noise.
set -e
export AR_EXP_ID=exp17
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=50000
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
