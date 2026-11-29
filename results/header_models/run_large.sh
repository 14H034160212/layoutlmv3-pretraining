#!/bin/bash
# LayoutLMv3-large on the lexical swap data, after the Qwen runs free GPU 4.
cd /data/qbao775/layoutlmv3-pretraining; export LAYOUTLMV3_WANDB_PROJECT=layoutlmv3-pretraining
R=/data/qbao775/datasets/realkie; O=results/header_models
while pgrep -f "qwen2b_swap" >/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=4 .venv/bin/python scripts/table_header_prefix.py --mode none --seeds 1 --model microsoft/layoutlmv3-large \
  --data $R/charities_swaplex_hdr_hf --value_substr YEAR_END --eval_train --lr 1.5e-5 --steps 4000 \
  --out $O/v3large_swaplex_lr15.json > $O/v3large_swaplex_lr15.log 2>&1
echo DONE
