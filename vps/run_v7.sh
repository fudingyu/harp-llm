#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup python -m harpll.o1_cot --data data/pilot_v7 --out out_v7 \
  --conditions F0 --seeds 20261113,20261114,20261115 --epochs 12 \
  --probe-every 2 --gen-batch 8 \
  > /root/harpll_cot_env/v7_train.log 2>&1 < /dev/null &
echo "started pid=$!"
