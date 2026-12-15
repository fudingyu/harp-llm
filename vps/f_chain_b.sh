#!/bin/bash
# F 轮 chainB(2026-11-28):F1 3-seed(s14/s15),配方按 F2 结果定后启动
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_f

python -m harpll.train_t3_grpo --seed 20261114 --data data/t2long \
  --out-root out_f1 --updates 600 --eval-every 100 --max-hours 3.5 \
  --kl-coef 0.01 --ent-target 0.15,0.30 --no-harness-check \
  > out_f/f1_s14.log 2>&1
touch out_f/F1_S14_DONE

python -m harpll.train_t3_grpo --seed 20261115 --data data/t2long \
  --out-root out_f1 --updates 600 --eval-every 100 --max-hours 3.5 \
  --kl-coef 0.01 --ent-target 0.15,0.30 --no-harness-check \
  > out_f/f1_s15.log 2>&1
touch out_f/F1_S15_DONE
