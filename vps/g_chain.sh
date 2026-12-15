#!/bin/bash
# G 轮 chain(2026-11-28):G1 延长跑(s13, out_f2 u200 → +800u, task-stop)+ G2-part1(F2 套件并行)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_g

# G1: 延长跑(熵停机退役;ref=v8;pass@8 两带监控;平台停止)
python -m harpll.train_t3_grpo --seed 20261113 --data data/t2long \
  --init-root out_f2 --out-root out_g1 --updates 800 --eval-every 100 \
  --max-hours 3.2 --kl-coef 0.01 --ent-target 0.15,0.30 \
  --no-harness-check --stop-mode task --passk-eval 8 \
  --deep-data data/ood_len3 \
  > out_g/g1_train.log 2>&1
echo $? > out_g/G1_RC
touch out_g/G1_DONE

# G2-part2: G1 被选 ckpt(final)套件
python -m harpll.t3_eval --root out_g1 --seed 20261113 --passk 64 \
  --out out_g/g1_t3eval.json > out_g/g1_t3eval.log 2>&1
python -m harpll.s0_diag --root out_g1 --temps 1.0 --k 64 \
  --out out_g/s0diag_g1.json > out_g/s0diag_g1.log 2>&1
python -m harpll.passk --ckpt-name out_g1 --seed 20261113 --pools t4comp \
  --out out_g/passk_t4_g1.json > out_g/passk_t4_g1.log 2>&1
python -m harpll.cot_eval_extra --root out_g1 --seed 20261113 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_g/g1_guard.json > out_g/g1_guard.log 2>&1
touch out_g/G2_G1_DONE
