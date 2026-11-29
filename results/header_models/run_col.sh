#!/bin/bash
# Column-header hint ('9,757@Prior' / '9,757@2015'), LayoutLMv3-base, lr 5e-5, 4000 steps, seed 1, on GPU 3.
cd /data/qbao775/layoutlmv3-pretraining
export LAYOUTLMV3_WANDB_PROJECT=layoutlmv3-pretraining
R=/data/qbao775/datasets/realkie; O=results/header_models
for v in swaplexcol swapcol; do
  CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/table_header_prefix.py --mode none --seeds 1 --data $R/charities_${v}_hdr_hf \
    --value_substr YEAR_END --eval_train --lr 5e-5 --steps 4000 --out $O/v3base_$v.json > $O/v3base_$v.log 2>&1
done
echo DONE
