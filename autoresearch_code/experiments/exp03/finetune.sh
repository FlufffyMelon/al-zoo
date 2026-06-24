#!/bin/bash
# exp03 — replay_buffer_sample_pct 0.5 -> 1.0 (Tier 4.9). Env-only lever, no code
# change: pinned to ar-base, behaviour changed via SIM_ override at runtime.
set -e
export AR_EXP_ID=exp03
export AR_COMMIT=0054efd10209f9f752da9eda5bc7ce5db0453e92
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
