#!/bin/bash
# 剂量曲线低点: 463 行 checkpoint × rollout 协议(仅 s13)。
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
while ! grep -q RANKER_DONE /root/harpll_cot_env/b_ranker.log 2>/dev/null; do sleep 30; done
set -x
python -m harpll.t1_value filter --root out_v5_f0_463 --data data/pilot_v5 --seed 20261113 \
  --splits ood_len,ood_comp --dir out_t1_rollout_463 --dump --gate-rollout
echo R463_DONE
' > /root/harpll_cot_env/b_463_rollout.log 2>&1 < /dev/null &
echo "463 rollout queued pid=$!"
