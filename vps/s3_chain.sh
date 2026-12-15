#!/bin/bash
# S3 三臂实验(2026-12-03 晚)
#
# 目的:测"把 BFS 前沿表作为输入"是否提升深带。
# 背景:§18 发现脱轨后 forced acc 从 0.944 掉到 0.443(≈随机),
#      模型缺的是"在偏离 gold 路径的状态上判断距离"。
#      S3 把距离直接写进题面,是最对症的方案。
#
# 三臂:
#   A: data/s3_v8 + view=nl_frontier + CTX=1280   <- 前沿表
#   B: data/pilot_v8 + view=nl + CTX=1280          <- 对照:同 CTX,无前沿表
#   基线: 已有(v8 配方, CTX=640): 0.60/0.44/0.08
#
# 判据(§21.4):
#   A > B 且 B ≈ 基线  => 前沿表有效
#   A ≈ B > 基线       => 只是 CTX 变大, S3 无效
#   两者都 ≈ 基线      => 都无效
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
mkdir -p out_s3

echo "=== S3-A: frontier table + CTX=1280 ==="
python -m harpll.train_b_sft --data data/s3_v8 --replay-data data/s3_v8 \
    --init-root out_k/best --out-root out_s3/A --seed 20261113 \
    --epochs 12 --lr 1e-5 --mix 0.3 --view nl_frontier --ctx 1280 \
    > out_s3/A_train.log 2>&1
python -m harpll.t3_eval --root out_s3/A --view nl_frontier \
    --frontier-layers 8 --out out_s3/A_t3.json > out_s3/A_eval.log 2>&1

echo "=== S3-B: no frontier, same CTX=1280 ==="
python -m harpll.train_b_sft --data data/pilot_v8 --replay-data data/pilot_v8 \
    --init-root out_k/best --out-root out_s3/B --seed 20261113 \
    --epochs 12 --lr 1e-5 --mix 0.3 --view nl --ctx 1280 \
    > out_s3/B_train.log 2>&1
python -m harpll.t3_eval --root out_s3/B --view nl \
    --out out_s3/B_t3.json > out_s3/B_eval.log 2>&1

echo "=== derail probe (深带, 正确口径) ==="
python -m harpll.derail_probe --root out_s3/A --data data/ood_len3 \
    --split ood_len3 --out out_s3/A_derail.json > out_s3/A_derail.log 2>&1
python -m harpll.derail_probe --root out_s3/B --data data/ood_len3 \
    --split ood_len3 --out out_s3/B_derail.json > out_s3/B_derail.log 2>&1

echo "=== S3 DONE ==="
