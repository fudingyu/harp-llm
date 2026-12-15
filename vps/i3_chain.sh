#!/bin/bash
# I3 链(深带覆盖):混合 16-40 GRPO -> 三带评测 -> 深带共识 -> 护栏
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_i3

# 混合数据 16-30 ⊕ 31-40(50/50)
mkdir -p data/t2mix
cat data/t2long/samples.jsonl data/t2long2/samples.jsonl > data/t2mix/samples.jsonl
wc -l data/t2mix/samples.jsonl

python -m harpll.train_t3_grpo --seed 20261113 --data data/t2mix \
  --out-root out_i3 --updates 600 --eval-every 100 --max-hours 2.2 \
  --kl-coef 0.01 --ent-target 0.15,0.30 --stop-mode task \
  --passk-eval 8 --deep-data data/ood_len3 --no-harness-check \
  > out_i/i3_train.log 2>&1
touch out_i/I3_TRAIN_DONE

python -m harpll.t3_eval --root out_i3 --seed 20261113 --passk 64 \
  --out out_i/i3_t3eval.json > out_i/i3_t3eval.log 2>&1
python -m harpll.sample_pool --root out_i3 --seed 20261113 --k 32 \
  --splits ood_len3 --outdir out_i3 > out_i/i3_pool.log 2>&1
python -m harpll.consensus_eval --pool out_i3/pool_ood_len3.json \
  --out out_i3/cons_ood_len3.json > out_i/i3_cons.log 2>&1
python -m harpll.cot_eval_extra --root out_i3 --seed 20261113 \
  --splits iid_val,iid_test,ood_comp,counterfactual \
  --gen-batch 16 --out out_i3/guard.json > out_i/i3_guard.log 2>&1
touch out_i/I3_DONE
