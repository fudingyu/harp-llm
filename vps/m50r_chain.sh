#!/bin/bash
# M50 复现(abs 格式基线),用于深带协议对比(2026-12-04 深夜)
#
# 背景:第二十三个错(§38)—— E1 只在带内测了协议,深带从未测。
#       v8 深带协议已测(见 out_calib_deep_v8.log)。
#       要回答"数据增益在协议下是否存活",需要 M50 的深带协议值。
#       M50 权重只在本地且 37MB 传输太慢 ⇒ 用同数据同配方在 VPS 重训。
#
# 配方 = 原 M50:pilot_v8 + long_train 混训(mix_M50)、6ep、从基座、CTX=2048。
# 与原 M50 的唯一差别是 seed 相同(20261113)、生成顺序可能不同 ⇒ 记为 M50r。
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_m50r

echo "=== M50r: abs 格式,mix_M50,6ep,从基座 ==="
python -m harpll.o1_cot --data data/mix_M50 --out out_m50r/R \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 \
    --probe-every 0 --gen-batch 4 --micro-batch 1 \
    > out_m50r/train.log 2>&1 || true

echo "=== 深带双口径 ==="
python _deep_one.py out_m50r/R m50r --free > out_m50r/deep.log 2>&1 || true

echo "=== M50R DONE ==="
