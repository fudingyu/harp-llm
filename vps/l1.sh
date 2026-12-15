#!/bin/bash
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_l

# 深带优先
python -m harpll.sample_pool --root out_k/best --seed 20261113 --k 32 \
  --splits ood_len3 --outdir out_l > out_l/pool3.log 2>&1
python -m harpll.pool_stats --pool out_l/pool_ood_len3.json \
  --out out_l/stats_oodlen3.json --ks 1,2,4,8,16,32 >> out_l/pool3.log 2>&1
python -m harpll.consensus_eval --pool out_l/pool_ood_len3.json \
  --out out_l/cons_oodlen3.json >> out_l/pool3.log 2>&1
touch out_l/L3_DONE

python -m harpll.sample_pool --root out_k/best --seed 20261113 --k 32 \
  --splits ood_len --outdir out_l > out_l/pool1.log 2>&1
python -m harpll.pool_stats --pool out_l/pool_ood_len.json \
  --out out_l/stats_oodlen.json --ks 1,2,4,8,16,32 >> out_l/pool1.log 2>&1
python -m harpll.consensus_eval --pool out_l/pool_ood_len.json \
  --out out_l/cons_oodlen.json >> out_l/pool1.log 2>&1
touch out_l/L1_DONE

python -m harpll.sample_pool --root out_k/best --seed 20261113 --k 32 \
  --splits ood_len2 --outdir out_l > out_l/pool2.log 2>&1
python -m harpll.pool_stats --pool out_l/pool_ood_len2.json \
  --out out_l/stats_oodlen2.json --ks 1,2,4,8,16,32 >> out_l/pool2.log 2>&1
python -m harpll.consensus_eval --pool out_l/pool_ood_len2.json \
  --out out_l/cons_oodlen2.json >> out_l/pool2.log 2>&1
touch out_l/L2_DONE
