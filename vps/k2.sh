#!/bin/bash
# K2: A* 全轨迹 SFT(三起点)-> 三带 greedy
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_k

for spec in "v8:out_v8" "u100:out_g1" "a06:out_j"; do
  tag=${spec%%:*}; root=${spec##*:}
  python -m harpll.train_b_sft --init-root $root --out-root out_k/b_$tag \
    --seed 20261113 --epochs 1 > out_k/k2_train_$tag.log 2>&1
  touch out_k/K2_${tag}_TRAIN_DONE
  python -m harpll.t3_eval --root out_k/b_$tag --seed 20261113 \
    --out out_k/b_${tag}_t3.json > out_k/k2_eval_$tag.log 2>&1
done
touch out_k/K2_GREEDY_DONE
