#!/bin/bash
# I3 精简评测:三带 greedy(无 passk)+ 深带 minlen@32 共识 + 护栏
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m harpll.t3_eval --root out_i3 --seed 20261113 \
  --out out_i/i3_t3eval_slim.json > out_i/i3_t3eval_slim.log 2>&1
touch out_i/I3_SLIM1_DONE

python -m harpll.sample_pool --root out_i3 --seed 20261113 --k 32 \
  --splits ood_len3 --outdir out_i3 > out_i/i3_pool.log 2>&1
python -m harpll.consensus_eval --pool out_i3/pool_ood_len3.json \
  --out out_i3/cons_ood_len3.json > out_i/i3_cons.log 2>&1
touch out_i/I3_SLIM2_DONE

python -m harpll.cot_eval_extra --root out_i3 --seed 20261113 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_i3/guard.json > out_i/i3_guard.log 2>&1
touch out_i/I3_DONE
