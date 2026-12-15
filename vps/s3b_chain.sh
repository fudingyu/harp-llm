#!/bin/bash
# S3 归因补测(2026-12-03 深夜)
#
# 起因:原 S3 两臂都 --init-root out_k/best 再训 12 ep,
#      而"基线 0.60/0.44/0.08"是 v8 从**基座**训 12 ep 的读数。
#      起点不同,不能直接比。必须先测 BEST 自己的三带读数。
#
# 本链只做一件事:评测 out_k/best 本身(CTX=640 默认口径)
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
mkdir -p out_s3

echo "=== BEST 自身三带(无 view 强制, CTX=640) ==="
python -m harpll.t3_eval --root out_k/best --seed 20261113 \
    --out out_s3/best_t3.json

echo "=== BEST 深带 derail(正确口径) ==="
python -m harpll.derail_probe --root out_k/best --data data/ood_len3 \
    --split ood_len3 --out out_s3/best_derail.json

echo "=== S3B DONE ==="
