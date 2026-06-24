#!/bin/bash
# exp01 — DFT eval of the force_loss_coef=0.04 checkpoint.
set -e
export AR_EXP_ID=exp01
export AR_COMMIT=f6341d67fbb6a77de8523ff4c7a10e39682f1e0e
export AR_AGENT_PATH=/home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/exp01/light_cp_epoch_final_nnp
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_eval.sh
