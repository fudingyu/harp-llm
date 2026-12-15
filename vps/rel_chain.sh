#!/bin/bash
# 格式 v2(相对索引"还剩 d 步")实验(2026-12-04)
#
# 动机:
#   协议天花板 = corridor+rooms 的 34 道非门题(7/34=21%),§36.5。
#   剩余失败是"门控唯一候选"上的执行错误 —— 模型知道方向但走错。
#   "还剩 d 步"把 BFS 距离直接写进状态,知道 d 后:
#     - 60% 的步候选唯一(不需要判断)
#     - 40% 只剩 2 选 1
#   而曼哈顿门控只能做到 36% 唯一。信息量远超门控。
#
# 重要:rel 是 **oracle 辅助输入**(d 来自 BFS),必须与"纯模型能力"分线报告。
#       这与 S3 前沿表同源,但 rel 只给一个标量,不给整张表。
#
# 三臂(全部从基座,6ep,CTX=2048):
#   R1: mix_RA + rel 格式           <- 相对索引
#   R2: mix_RA + abs 格式(对照)     <- M50 同配方,复现基线
#   参照:M50(已有)0.56/0.52/0.44
#
# 判据(两个口径都报!):
#   自由生成:R1 > R2 且 R1 深带 ≥0.55
#   协议:    R1 协议值 > R2 协议值(关键 —— 协议是项目默认)
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_rel

echo "=== R1: rel 格式 ==="
python -m harpll.o1_cot --data data/mix_M50 --out out_rel/R1 \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 --rel-format \
    --probe-every 0 --gen-batch 4 --micro-batch 1 \
    > out_rel/R1_train.log 2>&1 || true
python -m harpll.t3_eval --root out_rel/R1 --seed 20261113 --rel-format \
    --out out_rel/R1_t3.json > out_rel/R1_eval.log 2>&1 || true
python -m harpll.t1_value filter --root out_rel/R1 --data data/pilot_v8 \
    --splits ood_len --max-steps 90 --gate-rollout \
    > out_rel/R1_protocol.log 2>&1 || true
python -m harpll.t1_value filter --root out_rel/R1 --data data/pilot_v8 \
    --splits ood_len --max-steps 90 \
    > out_rel/R1_free.log 2>&1 || true

echo "=== R2: abs 对照 ==="
python -m harpll.o1_cot --data data/mix_M50 --out out_rel/R2 \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 \
    --probe-every 0 --gen-batch 4 --micro-batch 1 \
    > out_rel/R2_train.log 2>&1 || true
python -m harpll.t3_eval --root out_rel/R2 --seed 20261113 \
    --out out_rel/R2_t3.json > out_rel/R2_eval.log 2>&1 || true

echo "=== REL DONE ==="
