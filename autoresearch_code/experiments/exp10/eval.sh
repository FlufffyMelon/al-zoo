#!/bin/bash
# exp10 — DFT eval of the Huber-energy checkpoint. Pinned to ar/exp10.
set -e
export AR_EXP_ID=exp10
export AR_COMMIT=361d5decd3d90d11b6196291c12b848d5c5bd42c
export AR_AGENT_PATH=/home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/exp10/light_cp_epoch_final_nnp
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_eval.sh
