#!/bin/bash
cd /data/qbao775/layoutlmv3-pretraining; export LAYOUTLMV3_WANDB_PROJECT=layoutlmv3-pretraining
R=/data/qbao775/datasets/realkie; O=results/header_models
for cfg in "3e-5 1" "5e-5 2"; do set -- $cfg
  CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/table_header_prefix.py --mode none --seeds $2 --data $R/charities_swapcol_hdr_hf \
    --value_substr YEAR_END --eval_train --lr $1 --steps 4000 --out $O/v3base_swapcol_lr$1_s$2.json > $O/v3base_swapcol_lr$1_s$2.log 2>&1
done; echo DONE
