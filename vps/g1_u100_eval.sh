#!/bin/bash
# G1 u100 快照终评(被选 ckpt: moving-avg 0.79)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p out_g1u100/seed20261113/F0
cp out_g1/seed20261113/snap/u100.pt out_g1u100/seed20261113/F0/F0_lora.pt
python -m harpll.t3_eval --root out_g1u100 --seed 20261113 --passk 64 \
  --out out_g/g1u100_t3eval.json > out_g/g1u100_t3eval.log 2>&1
touch out_g/G1U100_EVAL_DONE
