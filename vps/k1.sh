#!/bin/bash
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_k

python -m harpll.d_prime --root out_g1 --seed 20261113 --data data/ood_len3 \
  --split ood_len3 --probs 0.2,0.4,0.6,0.8 --k 8 \
  --out out_k/dprime_u100.json > out_k/k1_u100.log 2>&1
touch out_k/K1_U100_DONE

python -m harpll.d_prime --root out_j --seed 20261113 --data data/ood_len3 \
  --split ood_len3 --probs 0.2,0.4,0.6,0.8 --k 8 \
  --out out_k/dprime_a06.json > out_k/k1_a06.log 2>&1
touch out_k/K1_A06_DONE
