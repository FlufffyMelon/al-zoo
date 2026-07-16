#!/bin/bash
# exp15 — differential LR: give the pretrained DimeNet++ backbone (self.net) 0.1x the
# readout head's LR, so the representation is preserved while the head/variance adapt.
# The one new *code* lever of round 3 (loss/replay families were flat across 2 rounds).
# Code pinned to ar/exp15-diff-lr; the scheduler now honours a per-param-group lr_scale
# (default 1.0 = exact baseline). Strong-data regime (buffer1.0 / epc20 / base20k), same
# as the exp11 control so the delta is attributable to the LR split alone.
set -e
export AR_EXP_ID=exp15
export AR_COMMIT=2580c143364d891d096ffb8c8e679d27f7f920b9
export SIM_REPLAY_BUFFER_SAMPLE_PCT=1.0
export SIM_NUM_EPOCHS_PER_CYCLE=20
export SIM_NUMBER_OF_BASE_DATASET_SAMPLES=20000
export SIM_BACKBONE_LR_SCALE=0.1
exec /home/jovyan/semenchuk/al-zoo/autoresearch_code/run_finetune.sh
