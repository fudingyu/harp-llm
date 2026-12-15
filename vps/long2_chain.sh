#!/bin/bash
# 长程训练集实验(2026-12-04) —— 只跑 L1(主实验)
#
# §25.5:训练集 topt ∈ [5,15],深带 [41,48],差 2.7 倍。
# 造长程训练集(topt 30-50,网格 16-24),从基座训,看深带是否跳。
#   - 跳 => 墙是数据分布
#   - 不跳 => 墙是模型容量/结构
#
# 注:L2(大网格+短路径)因生成器在"大网格上凑短路径"上效率太低,
#    暂缓。L1 单独就能回答主问题;L2 只用于区分"长度 vs 网格"。
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
mkdir -p out_long

echo "=== 确认 long_train 已就绪 ==="
python -c "
import json
r=[json.loads(l) for l in open('data/long_train/samples.jsonl',encoding='utf-8')]
L=sorted(x['complexity']['path_len'] for x in r)
print('n=%d topt min=%d med=%d max=%d'%(len(r),L[0],L[len(L)//2],L[-1]))
"

echo "=== L1: 长程训练集, 基座, 12 ep ==="
python -m harpll.o1_cot --data data/long_train --out out_long/L1 \
    --conditions F0 --seeds 20261113 --epochs 12 \
    --probe-every 4 --gen-batch 8 --micro-batch 2 \
    > out_long/L1_train.log 2>&1

echo "=== L1 三带评测 ==="
python -m harpll.t3_eval --root out_long/L1 --seed 20261113 \
    --out out_long/L1_t3.json > out_long/L1_eval.log 2>&1

echo "=== L1 derail ==="
python -m harpll.derail_probe --root out_long/L1 --data data/ood_len3 \
    --split ood_len3 --out out_long/L1_derail.json > out_long/L1_d.log 2>&1

echo "=== LONG2 DONE ==="
