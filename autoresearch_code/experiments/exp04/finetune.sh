#!/bin/bash
# exp04 — warmup_fraction 0.1 -> 0.05 (Tier 2.6 scheduler shape). Env-only lever,
# pinned to ar-base; shorter warmup reaches peak LR sooner each cycle.
set -e
export AR_EXP_ID=exp04
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_WARMUP_FRACTION=0.05
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
