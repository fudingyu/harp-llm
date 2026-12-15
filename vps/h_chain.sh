#!/bin/bash
# H 轮串行链(2026-11-29):H1 采样→共识评分→H3→H2b(全部串行,严禁并行评测)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_h

# H1: 采样三带(k=64,被选 ckpt)
python -m harpll.sample_pool --root out_g1 --seed 20261113 --k 64 \
  --splits ood_len,ood_len2,ood_len3 --outdir out_h > out_h/pool.log 2>&1
touch out_h/H1_POOL_DONE

# H1: 共识评分(CPU,三带)
for s in ood_len ood_len2 ood_len3; do
  python -m harpll.consensus_eval --pool out_h/pool_$s.json \
    --out out_h/cons_$s.json > out_h/cons_$s.log 2>&1
done
touch out_h/H1_CONS_DONE

# H3: s14/s15 pass@64 三带
python -m harpll.t3_eval --root out_f1 --seed 20261114 --passk 64 \
  --out out_h/h3_s14.json > out_h/h3_s14.log 2>&1
touch out_h/H3_S14_DONE
python -m harpll.t3_eval --root out_f1 --seed 20261115 --passk 64 \
  --out out_h/h3_s15.json > out_h/h3_s15.log 2>&1
touch out_h/H3_S15_DONE

# H2b: 对齐 SFT(u100 自蒸馏)+ 双通道复评
python -m harpll.sft_align --init-root out_g1 --seed 20261113 \
  --out-root out_h --epochs 1 > out_h/h2_sft.log 2>&1
touch out_h/H2_SFT_DONE
python -m harpll.s0_diag --root out_h --temps 1.0 --k 64 \
  --out out_h/s0diag_h.json > out_h/s0diag_h.log 2>&1
python -m harpll.t3_eval --root out_h --seed 20261113 --passk 64 \
  --out out_h/h_t3eval.json > out_h/h_t3eval.log 2>&1
python -m harpll.cot_eval_extra --root out_h --seed 20261113 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_h/h_guard.json > out_h/h_guard.log 2>&1
touch out_h/H2_EVAL_DONE
