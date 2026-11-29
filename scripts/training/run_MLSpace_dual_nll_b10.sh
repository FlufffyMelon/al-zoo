#!/bin/bash
# Re-run of the beta_nll=1.0 arm alone. The 2026-09-16 sweep job was Terminated
# by the cluster at epoch 23 of 30 with beta 0.0 and 0.5 already complete, so
# only this arm is missing. Same body, same 2 GPU / 30 epochs / batch 64, so the
# result stays comparable with the other two.
set -e
export DUAL_NLL_BETAS="1.0:b10"
exec "$(dirname "$(realpath "$0")")/run_MLSpace_dual_nll_sweep.sh"