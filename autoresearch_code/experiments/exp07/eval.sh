#!/bin/bash
# exp07 — DFT eval of the variance-floor checkpoint. Pinned to ar/exp07.
set -e
export AR_EXP_ID=exp07
export AR_COMMIT=e2a38247b9c123f9d528cddb7daa22c39c7a5a7b
export AR_AGENT_PATH=/home/jovyan/semenchuk/al-zoo/autoresearch_code/runs/exp07/light_cp_epoch_final_nnp
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_eval.sh
