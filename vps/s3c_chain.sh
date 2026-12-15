#!/bin/bash
# S3 修正版(2026-12-04 凌晨)
#
# 修两个缺陷:
#   1. 前沿表截断从终点侧切 => 深带起点覆盖率 0%。改为保留终点层+脚下层 => 98%。
#   2. 12 epoch 过训(loss 在 ep1 就 0)导致整体退化 4-18pp。改为 1 epoch。
#
# 四臂,全部 --init-root out_k/best,全部 1 epoch:
#   C1: 修好的前沿表, CTX=1280
#   C2: 无前沿表(对照), CTX=1280
#   C0: 不动 BEST, 直接评测(就是 0.80/0.68/0.32, 已有 best_t3.json)
#
# 判据: C1 vs C2,且都以 C0=0.80/0.68/0.32 为基线。
#   若 C1 > C2 且 C1 > C0 => 前沿表有效
#   若 C1 ≈ C2 ≈ C0       => 1 epoch 不动能力, 表也无用
#   若 C1 ≈ C2 < C0       => 仍有过训/分布偏移, 需查
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
mkdir -p out_s3

echo "=== 重新生成 s3_v8(用修好的 frontier.py) ==="
python -m harpll.frontier --data data/pilot_v8 --split train \
    --out data/s3v2 --max-layers 8 --verify 2>&1 | tail -5
python -m harpll.frontier --data data/pilot_v8 --split train \
    --out data/s3v2 --max-layers 8 2>&1 | tail -3

echo "=== C1: 修好的前沿表, 1 epoch, CTX=1280 ==="
python -m harpll.train_b_sft --data data/s3v2 --replay-data data/s3v2 \
    --init-root out_k/best --out-root out_s3/C1 --seed 20261113 \
    --epochs 1 --lr 1e-5 --mix 0.3 --view nl_frontier --ctx 1280 \
    > out_s3/C1_train.log 2>&1
python -m harpll.t3_eval --root out_s3/C1 --view nl_frontier \
    --frontier-layers 8 --out out_s3/C1_t3.json > out_s3/C1_eval.log 2>&1

echo "=== C2: 无前沿表对照, 1 epoch, CTX=1280 ==="
python -m harpll.train_b_sft --data data/pilot_v8 --replay-data data/pilot_v8 \
    --init-root out_k/best --out-root out_s3/C2 --seed 20261113 \
    --epochs 1 --lr 1e-5 --mix 0.3 --view nl --ctx 1280 \
    > out_s3/C2_train.log 2>&1
python -m harpll.t3_eval --root out_s3/C2 --view nl \
    --out out_s3/C2_t3.json > out_s3/C2_eval.log 2>&1

echo "=== derail(深带) ==="
python -m harpll.derail_probe --root out_s3/C1 --data data/ood_len3 \
    --split ood_len3 --out out_s3/C1_derail.json > out_s3/C1_derail.log 2>&1
python -m harpll.derail_probe --root out_s3/C2 --data data/ood_len3 \
    --split ood_len3 --out out_s3/C2_derail.json > out_s3/C2_derail.log 2>&1

echo "=== S3C DONE ==="
