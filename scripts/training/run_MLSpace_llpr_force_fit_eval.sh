#!/bin/bash
# MLSpace 1-GPU job body: fit + calibrate + evaluate BOTH LLPR branches (energy
# and forces) on the plain DimeNet++ nabla-large baseline. Running both in one
# job keeps the comparison apples-to-apples — same covariance split, same
# calibration split, same test subsample.
#
# Thin wrapper: it only sets the knobs and defers to the generic body, since
# mlspace_submit.py cannot pass environment variables to the node.
#
# Submit with scripts/utils/mlspace_submit.py — do NOT run this .sh directly.
set -e

REPO="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
export LLPR_OUT="$REPO/results/llpr_force_fit_eval_v1"
export LLPR_TARGET=both
# The force branch needs K=50 backward passes per batch, so the 115k-structure
# trajectory set is subsampled rather than evaluated in full.
export LLPR_MAX_EVAL=20000
# The vmapped backward keeps one gradient buffer per feature component alive at
# once, and DimeNet's triplet tensors are the largest thing in that graph, so
# the Jacobian is taken 10 components at a time on a reduced batch.
export LLPR_JAC_CHUNK=10
export LLPR_COV_BS=16
export LLPR_EVAL_BS=16
export LLPR_FORCE_E_WEIGHT=0.0

exec "$REPO/scripts/training/run_MLSpace_llpr_fit_eval.sh"
