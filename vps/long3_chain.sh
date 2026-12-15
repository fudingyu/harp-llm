#!/bin/bash
# L1 修正版(2026-12-04) —— 加 --ctx 2048,避免长程序列被左截断
#
# 上一版缺陷:o1_cot 默认 CTX=640 且左截断 ids[-CTX:],
#   long_train(topt 30-50)1500/1500 条全部被截到 640,题面头部被砍。
#   ⇒ 模型看到的是"没有题面的后半段",实验不干净。
# 修正:--ctx 2048(最长 ~1400 tok,留足余量)。
# 另:micro-batch 降到 1(2048 序列 + 8 累积)。
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_long

echo "=== 确认截断已消除 ==="
python -c "
import sys; sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import load_tok
from harpll.o1_cot import build_rows
tok=load_tok()
rows=build_rows('data/long_train',tok,'train',fmt='cot',seed=1,ctx=2048)
L=[len(r[0]) for r in rows]
print('ctx=2048: n=%d len min=%d med=%d max=%d ; 触顶 %d'%(
  len(L),min(L),sorted(L)[len(L)//2],max(L),sum(1 for x in L if x>=2048)))
"

echo "=== L1: 长程训练集, 基座, CTX=2048, 12 ep ==="
python -m harpll.o1_cot --data data/long_train --out out_long/L1 \
    --conditions F0 --seeds 20261113 --epochs 12 --ctx 2048 \
    --probe-every 4 --gen-batch 4 --micro-batch 1 \
    > out_long/L1_train.log 2>&1

echo "=== L1 三带评测 ==="
python -m harpll.t3_eval --root out_long/L1 --seed 20261113 \
    --out out_long/L1_t3.json > out_long/L1_eval.log 2>&1

echo "=== L1 derail ==="
python -m harpll.derail_probe --root out_long/L1 --data data/ood_len3 \
    --split ood_len3 --out out_long/L1_derail.json > out_long/L1_d.log 2>&1

echo "=== LONG3 DONE ==="
