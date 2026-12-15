#!/bin/bash
# I 轮链(2026-11-29):I2 共识重测 -> I1 s14 -> I1 s15 -> (条件) I3
# 纪律:全部串行,严禁并行(曾 OOM 互杀)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_i

# ---- I2: H ckpt 共识采样(k=32:带内 + 深带) ----
python -m harpll.sample_pool --root out_h --seed 20261113 --k 32 \
  --splits ood_len,ood_len3 --outdir out_i > out_i/i2_pool.log 2>&1
python -m harpll.consensus_eval --pool out_i/pool_ood_len.json \
  --out out_i/cons_ood_len.json > out_i/i2_cons1.log 2>&1
python -m harpll.consensus_eval --pool out_i/pool_ood_len3.json \
  --out out_i/cons_ood_len3.json > out_i/i2_cons3.log 2>&1
touch out_i/I2_DONE

# ---- I1 s14 ----
python -m harpll.sft_align --init-root out_f1 --seed 20261114 \
  --sft-data data/h2sft_s14 --out-root out_i --epochs 1 \
  > out_i/i1_s14_sft.log 2>&1
python -m harpll.s0_diag --root out_i --seed 20261114 --temps 1.0 --k 64 \
  --out out_i/s0diag_s14.json > out_i/i1_s14_cot.log 2>&1
python -m harpll.t3_eval --root out_i --seed 20261114 --passk 64 \
  --out out_i/t3eval_s14.json > out_i/i1_s14_t3.log 2>&1
python -m harpll.cot_eval_extra --root out_i --seed 20261114 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_i/guard_s14.json > out_i/i1_s14_guard.log 2>&1
touch out_i/I1_S14_DONE

# ---- I1 s15 ----
python -m harpll.sft_align --init-root out_f1 --seed 20261115 \
  --sft-data data/h2sft_s15 --out-root out_i --epochs 1 \
  > out_i/i1_s15_sft.log 2>&1
python -m harpll.s0_diag --root out_i --seed 20261115 --temps 1.0 --k 64 \
  --out out_i/s0diag_s15.json > out_i/i1_s15_cot.log 2>&1
python -m harpll.t3_eval --root out_i --seed 20261115 --passk 64 \
  --out out_i/t3eval_s15.json > out_i/i1_s15_t3.log 2>&1
python -m harpll.cot_eval_extra --root out_i --seed 20261115 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_i/guard_s15.json > out_i/i1_s15_guard.log 2>&1
touch out_i/I1_S15_DONE
