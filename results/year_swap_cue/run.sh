#!/bin/bash
# Positive control: lexical swap data, plus '*' on every number token of swapped pages (swap visible locally).
# If LayoutLMv3 still cannot tell current from prior here, the pipeline (not header reading) is the problem.
cd /data/qbao775/layoutlmv3-pretraining
export LAYOUTLMV3_WANDB_PROJECT=layoutlmv3-pretraining
R=/data/qbao775/datasets/realkie
CUDA_VISIBLE_DEVICES=4 .venv/bin/python scripts/table_header_prefix.py --mode none --seeds 1 2 3 --data $R/charities_swapcue_hdr_hf \
  --value_substr YEAR_END --out results/year_swap_cue/v3_none.json > results/year_swap_cue/v3_none.log 2>&1
echo DONE
