#!/bin/bash
# exp00 — DFT eval of the baseline control checkpoint.
set -e
export AR_EXP_ID=exp00
export AR_COMMIT=cfeaae1d68a1bd6c87cf52d58daba197501ca9e4
export AR_AGENT_PATH=/home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/exp00/light_cp_epoch_final_nnp
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_eval.sh
