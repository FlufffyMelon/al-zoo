#!/bin/bash
# exp01 — force_loss_coef 0.01 -> 0.04 (Tier 1.2 energy/force balance).
# Code change committed at AR_COMMIT; no SIM_* overrides.
set -e
export AR_EXP_ID=exp01
export AR_COMMIT=f6341d67fbb6a77de8523ff4c7a10e39682f1e0e
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
