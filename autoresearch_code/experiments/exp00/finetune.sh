#!/bin/bash
# exp00 — unmodified baseline (in-sim control). Defines the reference all deltas
# are measured against. No code change; pinned to ar-base.
set -e
export AR_EXP_ID=exp00
export AR_COMMIT=cfeaae1d68a1bd6c87cf52d58daba197501ca9e4
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
