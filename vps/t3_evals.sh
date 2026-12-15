#!/bin/bash
# T3 终评链(2026-11-28):三分支动作级评测 + 护栏 CoT 评测
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m harpll.t3_eval --root out_t3 --seed 20261113 \
  --out out_t3/t3_eval.json > out_t3/t3_eval.log 2>&1
echo $? > out_t3/EVAL_RC
touch out_t3/EVAL1_DONE

python -m harpll.cot_eval_extra --root out_t3 --seed 20261113 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_t3/guard_eval.json \
  > out_t3/guard_eval.log 2>&1
echo $? > out_t3/GUARD_RC
touch out_t3/EVAL2_DONE
