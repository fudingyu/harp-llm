#!/bin/bash
# 外推检验(2026-12-04 第二批次)
#
# 问题:M50 训的是 30-50 步。它学到的是"长程规划能力",还是"记住 30-50 这个长度带"?
# 做法:生成 51-65 步的题(训练集里完全没有),直接评测,零训练。
#
#   - 若 M50 在 51-65 上仍有可观成功率(如 >0.25) => 学到的是可迁移的规划能力
#   - 若掉到接近 0 => 学的是长度模式,外推失败
#
# 同时对比 BEST 与 v8,看谁的衰减更慢。
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
mkdir -p out_ext

echo "=== 生成 51-65 步外推集 ==="
python -m harpll.gen_long_train --out data/ood_len4 --n 50 \
    --lo 51 --hi 65 --split ood_len4 --id-prefix T1-L4 \
    --dedup data/pilot_v8,data/ood_len2,data/ood_len3,data/long_train \
    > out_ext/gen.log 2>&1
tail -4 out_ext/gen.log

echo "=== 评测:M50 / BEST / v8 在 51-65 上 ==="
python -m harpll.t3_eval --root out_mix/M50 --seed 20261113 \
    --out out_ext/M50_l4.json > out_ext/M50_l4.log 2>&1 || true
python -m harpll.t3_eval --root out_k/best --seed 20261113 \
    --out out_ext/best_l4.json > out_ext/best_l4.log 2>&1 || true
python -m harpll.t3_eval --root out_v8 --seed 20261113 \
    --out out_ext/v8_l4.json > out_ext/v8_l4.log 2>&1 || true

echo "=== EXTRAP DONE ==="
