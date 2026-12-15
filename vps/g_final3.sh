#!/bin/bash
# G 轮收尾 final3(直接执行;T4-F2 已由 g2_f2 完成=0.80)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1) T4 保留(u100 ckpt;对照 v8 0.70 / F2 0.80)
python -m harpll.passk --ckpt-name out_g1 --seed 20261113 --pools t4comp \
  --out out_g/passk_t4_g1u100.json > out_g/passk_t4_g1u100.log 2>&1
touch out_g/R2_DONE

# 2) 护栏(u100 ckpt)
python -m harpll.cot_eval_extra --root out_g1 --seed 20261113 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_g/g1_guard.json > out_g/g1_guard.log 2>&1
touch out_g/R3_DONE

# 3) u100 三分支 + pass@64
python -m harpll.t3_eval --root out_g1 --seed 20261113 --passk 64 \
  --out out_g/g1u100_t3eval.json > out_g/g1u100_t3eval.log 2>&1
touch out_g/R4_DONE
