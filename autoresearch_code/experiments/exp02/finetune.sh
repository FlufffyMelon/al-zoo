#!/bin/bash
# exp02 — beta-NLL (beta=0.5) in NLLLossMVE (Tier 1.1 force-loss robustness).
# Code change committed at AR_COMMIT; no SIM_* overrides.
set -e
export AR_EXP_ID=exp02
export AR_COMMIT=21ad7827e39ee25355a69a8a6aa36dd7a0739ec2
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
