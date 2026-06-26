#!/bin/bash
# exp06 — DFT eval of the buffer-loss-weight checkpoint. Pinned to ar/exp06 (same
# commit as finetune); SIM levers do not affect eval.
set -e
export AR_EXP_ID=exp06
export AR_COMMIT=6ed9ea9f6903bcb23f026557a97d8fd137323ad6
export AR_AGENT_PATH=/home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/exp06/light_cp_epoch_final_nnp
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_eval.sh
