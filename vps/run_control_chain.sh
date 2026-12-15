#!/bin/bash
# 对照链:等 B 链完成后跑 v5-fast 对照 + v7 T4 生成诊断。
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f 'harpll.o1_cot' > /dev/null || pgrep -f 'harpll.cot_eval_extra' > /dev/null || pgrep -f 'harpll.t1_' > /dev/null; do sleep 20; done
nohup bash -c '
python -m harpll.o1_cot --data data/pilot_v5 --out out_v5_fastctl \
  --conditions F0 --seeds 20261113 --epochs 12 \
  --probe-every 2 --gen-batch 16 --micro-batch 8
echo V5_FASTCTL_DONE
' > /root/harpll_cot_env/v5_fastctl.log 2>&1 < /dev/null &
echo "control chain queued pid=$!"
