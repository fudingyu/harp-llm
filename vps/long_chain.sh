#!/bin/bash
# 长程训练集实验(2026-12-04) —— 检验"深带墙 = 数据分布"假说(§25.5)
#
# 背景:
#   训练集 topt ∈ [5,15](max 15),深带 ood_len3 topt ∈ [41,48]。
#   网格同时从 7x7 涨到 20x20,与长度完全共线。
#   三臂拆开这两个变量:
#     L1: 大网格 + 长路径 (topt 30-50)  <- 长度是关键?
#     L2: 大网格 + 短路径 (topt  5-15)  <- 网格是关键?
#     L3: 现有 pilot_v8 (小网格+短路径) = v8 基线 0.60/0.44/0.08(已有)
#
# 全部从**基座**训(--init-root none),避开"续训 BEST 无信息"的坑(§23)。
# 12 epoch,与 v8 配方一致。
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
mkdir -p out_long

echo "=== 生成两套训练集(各 1500) ==="
python -m harpll.gen_long_train --out data/long_train --n 1500 \
    > out_long/gen_long.log 2>&1
python -m harpll.gen_long_train --out data/bigshort_train --n 1500 --big-short \
    > out_long/gen_short.log 2>&1
tail -3 out_long/gen_long.log; tail -3 out_long/gen_short.log

echo "=== L1: 大网格+长路径, 基座, 12 ep ==="
python -m harpll.o1_cot --data data/long_train --out out_long/L1 \
    --conditions F0 --seeds 20261113 --epochs 12 \
    --probe-every 4 --gen-batch 16 --micro-batch 8 \
    > out_long/L1_train.log 2>&1
python -m harpll.t3_eval --root out_long/L1 --seed 20261113 \
    --out out_long/L1_t3.json > out_long/L1_eval.log 2>&1

echo "=== L2: 大网格+短路径, 基座, 12 ep ==="
python -m harpll.o1_cot --data data/bigshort_train --out out_long/L2 \
    --conditions F0 --seeds 20261113 --epochs 12 \
    --probe-every 4 --gen-batch 16 --micro-batch 8 \
    > out_long/L2_train.log 2>&1
python -m harpll.t3_eval --root out_long/L2 --seed 20261113 \
    --out out_long/L2_t3.json > out_long/L2_eval.log 2>&1

echo "=== derail ==="
python -m harpll.derail_probe --root out_long/L1 --data data/ood_len3 \
    --split ood_len3 --out out_long/L1_derail.json > out_long/L1_d.log 2>&1
python -m harpll.derail_probe --root out_long/L2 --data data/ood_len3 \
    --split ood_len3 --out out_long/L2_derail.json > out_long/L2_d.log 2>&1

echo "=== LONG DONE ==="
