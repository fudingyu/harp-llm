#!/bin/bash
# G 轮最终串行队列(等 u100 t3eval 落盘后依次执行;一次一个)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while [ ! -f out_g/g1u100_t3eval.json ]; do sleep 60; done

# 1) T4 保留(u100 ckpt)对照 v8 的 0.70
python -m harpll.passk --ckpt-name out_g1 --seed 20261113 --pools t4comp \
  --out out_g/passk_t4_g1u100.json > out_g/passk_t4_g1u100.log 2>&1
touch out_g/Q1_DONE

# 2) 护栏(u100 ckpt)
python -m harpll.cot_eval_extra --root out_g1 --seed 20261113 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_g/g1_guard.json > out_g/g1_guard.log 2>&1
touch out_g/Q2_DONE

# 3) F2 CoT 双口径
python -m harpll.s0_diag --root out_f2 --temps 1.0 --k 64 \
  --out out_g/s0diag_f2.json > out_g/s0diag_f2.log 2>&1
touch out_g/Q3_DONE

# 4) F2 T4 保留
python -m harpll.passk --ckpt-name out_f2 --seed 20261113 --pools t4comp \
  --out out_g/passk_t4_f2.json > out_g/passk_t4_f2.log 2>&1
touch out_g/Q4_DONE

# 5) F2 三分支 greedy
python -m harpll.t3_eval --root out_f2 --seed 20261113 \
  --out out_g/f2_t3eval.json > out_g/f2_t3eval.log 2>&1
touch out_g/Q5_DONE
