#!/bin/bash
# Qwen tagger on headerless chunks of the year-swap charities data: alone / pages / prefix, 4 jobs at a time on GPU 4.
cd /data/qbao775/qwen_tokcls; export HF_HOME=/home/qbao775/.cache/huggingface
O=/data/qbao775/layoutlmv3-pretraining/results/qwen_cuts
jobs_list=()
for s in 1 2 3; do for m in alone pages prefix; do jobs_list+=("2B $m $s"); done; done
for m in alone pages prefix; do jobs_list+=("0.8B $m 1"); done
for j in "${jobs_list[@]}"; do set -- $j
  while [ $(pgrep -fc "train_tokcls_cuts.py") -ge 4 ]; do sleep 30; done
  CUDA_VISIBLE_DEVICES=4 nohup .venv/bin/python train_tokcls_cuts.py --model Qwen/Qwen3.5-$1 --mode $2 --seed $3 \
    --out $O/q$1_$2_s$3.json > $O/q$1_$2_s$3.log 2>&1 &
  sleep 60
done
wait; echo DONE
