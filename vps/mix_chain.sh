#!/bin/bash
# 混训实验(2026-12-04) —— 把 L1 的发现变成可用配方
#
# L1 证明:长程数据把深带从 0.08 推到 0.34,但带内从 0.60 掉到 0.44。
# 混训目标:短程(保带内)+ 长程(提深带)同时进训练集。
#
# 两臂:
#   M50: pilot_v8(3168 行) + long_train(1500 行) 各半 → 混成 ~4668 行
#   M25: pilot_v8 全量 + long_train 的 25%(375 行) → 长程只做"补充"
#
# 全部从基座训,CTX=2048(长程需要)。
# 判据:带内 ≥0.55 且 深带 ≥0.30 ⇒ 混训成功。
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_mix

echo "=== 构造混训数据 ==="
python - <<'PYEOF'
import json, os, random
def load(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')]
short = load('data/pilot_v8/samples.jsonl')
long_ = load('data/long_train/samples.jsonl')
rng = random.Random(20261204)

for tag, n_long in [('M50', len(long_)), ('M25', len(long_)//4)]:
    sel = rng.sample(long_, n_long)
    out = short + sel
    d = f'data/mix_{tag}'
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d,'samples.jsonl'),'w',encoding='utf-8') as f:
        for r in out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    nl = sum(1 for r in out if r.get('meta',{}).get('longtrain'))
    print(f'[mix] {tag}: total={len(out)} long={nl} short={len(out)-nl} -> {d}')
PYEOF

echo "=== M50: 短程+长程 各半 ==="
python -m harpll.o1_cot --data data/mix_M50 --out out_mix/M50 \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 \
    --probe-every 0 --gen-batch 4 --micro-batch 1 \
    > out_mix/M50_train.log 2>&1
python -m harpll.t3_eval --root out_mix/M50 --seed 20261113 \
    --out out_mix/M50_t3.json > out_mix/M50_eval.log 2>&1

echo "=== M25 SKIPPED (time) ==="
exit 0
#
python -m harpll.o1_cot --data data/mix_M25 --out out_mix/M25 \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 \
    --probe-every 0 --gen-batch 4 --micro-batch 1 \
    > out_mix/M25_train.log 2>&1
python -m harpll.t3_eval --root out_mix/M25 --seed 20261113 \
    --out out_mix/M25_t3.json > out_mix/M25_eval.log 2>&1

echo "=== MIX DONE ==="
