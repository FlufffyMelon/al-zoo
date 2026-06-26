#!/bin/bash
# exp09 — DFT eval of the prioritized-replay checkpoint. Pinned to ar/exp09; SIM
# levers do not affect eval.
set -e
export AR_EXP_ID=exp09
export AR_COMMIT=d3421e24034de9e27239e86f310c48077794c00e
export AR_AGENT_PATH=/home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/exp09/light_cp_epoch_final_nnp
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_eval.sh
