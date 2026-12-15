#!/bin/bash
# G2-part1: F2 ckpt 套件(与 G1 训练并行)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_g

python -m harpll.t3_eval --root out_f2 --seed 20261113 --passk 64 \
  --out out_g/f2_t3eval_pk.json > out_g/f2_t3eval_pk.log 2>&1
python -m harpll.s0_diag --root out_f2 --temps 1.0 --k 64 \
  --out out_g/s0diag_f2.json > out_g/s0diag_f2.log 2>&1
python -m harpll.passk --ckpt-name out_f2 --seed 20261113 --pools t4comp \
  --out out_g/passk_t4_f2.json > out_g/passk_t4_f2.log 2>&1
touch out_g/G2_F2_DONE
