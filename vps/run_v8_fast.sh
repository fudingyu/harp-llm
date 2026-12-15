#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup python -m harpll.o1_cot --data data/pilot_v8 --out out_v8 \
  --conditions F0 --seeds 20261113,20261114,20261115 --epochs 12 \
  --probe-every 2 --gen-batch 16 --micro-batch 8 \
  > /root/harpll_cot_env/v8_train.log 2>&1 < /dev/null &
echo "v8 train started pid=$!"
