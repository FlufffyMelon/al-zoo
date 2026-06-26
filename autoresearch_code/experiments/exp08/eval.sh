#!/bin/bash
# exp08 — DFT eval of the Huber-force checkpoint. Pinned to ar/exp08.
set -e
export AR_EXP_ID=exp08
export AR_COMMIT=89d4bd86fe9184f8402020f7af94f064555ea735
export AR_AGENT_PATH=/home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/exp08/light_cp_epoch_final_nnp
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_eval.sh
