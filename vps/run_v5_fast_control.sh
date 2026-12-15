#!/bin/bash
# 对照: v5 数据 + 快速环境(FLA/micro8/gen16),与 v7 同配方。
# 若此臂 T4 ood 也归零 → 混杂在快速环境;若正常 → 混杂在 v7 数据。
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup python -m harpll.o1_cot --data data/pilot_v5 --out out_v5_fastctl \
  --conditions F0 --seeds 20261113 --epochs 12 \
  --probe-every 2 --gen-batch 16 --micro-batch 8 \
  > /root/harpll_cot_env/v5_fastctl.log 2>&1 < /dev/null &
echo "v5 fast control started pid=$!"
