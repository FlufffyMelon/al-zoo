#!/bin/bash
# exp05 — reset_optimizer_per_cycle=true (Tier 2.4). Env-only lever, pinned to
# ar-base; resets AdamW moments at the start of each AL cycle.
set -e
export AR_EXP_ID=exp05
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_RESET_OPTIMIZER=true
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
