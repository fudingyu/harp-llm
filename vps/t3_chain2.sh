#!/bin/bash
# T3 chain2(2026-11-28):仅 A(GRPO+PBRS pilot);P0 已单独完成
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_t3

python -m harpll.train_t3_grpo --seed 20261113 --data data/t2long \
  --out-root out_t3 --updates 600 --eval-every 100 --max-hours 3.5 \
  > out_t3/a_train.log 2>&1
echo $? > out_t3/A_RC
touch out_t3/A_DONE
