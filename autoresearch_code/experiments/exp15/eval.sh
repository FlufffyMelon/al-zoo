#!/bin/bash
# exp15 — DFT eval of the differential-LR checkpoint. Pinned to ar/exp15-diff-lr;
# the LR-split code does not affect eval.
set -e
export AR_EXP_ID=exp15
export AR_COMMIT=2580c143364d891d096ffb8c8e679d27f7f920b9
export AR_AGENT_PATH=/home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/exp15/light_cp_epoch_final_nnp
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_eval.sh
