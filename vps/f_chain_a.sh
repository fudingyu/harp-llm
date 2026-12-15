#!/bin/bash
# F 轮 chainA(2026-11-28):F4 门控叠加 -> F2 配方v2 -> F3 混合16-40
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_f

# F4: T3 ckpt 三模式 x 三 split(零训练)
python -m harpll.t0_stepgate --root out_t3 --seed 20261113 \
  --split ood_len --out out_f/f4_oodlen.json > out_f/f4.log 2>&1
python -m harpll.t0_stepgate --root out_t3 --seed 20261113 \
  --data data/ood_len2 --split ood_len2 --out out_f/f4_oodlen2.json >> out_f/f4.log 2>&1
python -m harpll.t0_stepgate --root out_t3 --seed 20261113 \
  --data data/ood_len3 --split ood_len3 --out out_f/f4_oodlen3.json >> out_f/f4.log 2>&1
touch out_f/F4_DONE

# F2: 配方v2(kl 0.01 + AEnt 熵带 + AEPO 温度门控),起点 v8
python -m harpll.train_t3_grpo --seed 20261113 --data data/t2long \
  --out-root out_f2 --updates 600 --eval-every 100 --max-hours 3.5 \
  --kl-coef 0.01 --ent-target 0.15,0.30 --no-harness-check \
  > out_f/f2_train.log 2>&1
touch out_f/F2_DONE

# F3: 混合 16-40(t2mix),起点 v8,同 v2 配方
# 等 t2long2 生成完成(并发 gen_t2long2),再合成 t2mix
while [ ! -f data/t2long2/manifest.json ]; do sleep 30; done
mkdir -p data/t2mix
cat data/t2long/samples.jsonl data/t2long2/samples.jsonl > data/t2mix/samples.jsonl
cp data/t2long2/manifest.json data/t2mix/manifest_t2long2.json 2>/dev/null || true
wc -l data/t2mix/samples.jsonl
python -m harpll.train_t3_grpo --seed 20261113 --data data/t2mix \
  --out-root out_f3 --updates 600 --eval-every 100 --max-hours 3.5 \
  --kl-coef 0.01 --ent-target 0.15,0.30 --no-harness-check \
  > out_f/f3_train.log 2>&1
touch out_f/F3_DONE
