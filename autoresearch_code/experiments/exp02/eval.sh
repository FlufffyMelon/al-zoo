#!/bin/bash
# exp02 — DFT eval of the beta-NLL checkpoint. Same commit as finetune so the
# modified loss code is loaded (loss code is not touched at eval, but keep parity).
set -e
export AR_EXP_ID=exp02
export AR_COMMIT=21ad7827e39ee25355a69a8a6aa36dd7a0739ec2
export AR_AGENT_PATH=/home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/exp02/light_cp_epoch_final_nnp
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_eval.sh
