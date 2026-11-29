#!/bin/bash
# Diagnostic: is 2000 steps too short to learn to read the header? LayoutLMv3 none, lexical swap data, 8000 steps, seeds 1-2.
cd /data/qbao775/layoutlmv3-pretraining
export LAYOUTLMV3_WANDB_PROJECT=layoutlmv3-pretraining
R=/data/qbao775/datasets/realkie
CUDA_VISIBLE_DEVICES=4 .venv/bin/python scripts/table_header_prefix.py --mode none --seeds 1 2 --steps 8000 --data $R/charities_swaplex_hdr_hf \
  --cuts $R/charities_swaplex_cuts_hf --train_cuts $R/charities_swaplex_train_cuts_hf --value_substr YEAR_END \
  --out results/year_swap_lexical_long/v3_none_8000.json > results/year_swap_lexical_long/v3_none_8000.log 2>&1
echo DONE
