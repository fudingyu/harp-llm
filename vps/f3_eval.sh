#!/bin/bash
# F3 终评(并行于 F1 训练)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m harpll.t3_eval --root out_f3 --seed 20261113 \
  --out out_f/f3_t3eval.json > out_f/f3_t3eval.log 2>&1
python -m harpll.cot_eval_extra --root out_f3 --seed 20261113 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_f/f3_guard.json > out_f/f3_guard.log 2>&1
touch out_f/F3_EVAL_DONE
