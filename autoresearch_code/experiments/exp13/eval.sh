#!/bin/bash
# exp13 — DFT eval of the base50k checkpoint. Env-only regime does not affect eval;
# pinned to ar-base (same as finetune).
set -e
export AR_EXP_ID=exp13
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export AR_AGENT_PATH=/home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/exp13/light_cp_epoch_final_nnp
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_eval.sh
