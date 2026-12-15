#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
set -x
for S in 20261113 20261114 20261115; do
python -m harpll.t1_value filter --root out_v7 --data data/pilot_v5 --seed $S \
  --splits ood_len,ood_comp --dir out_t1_rollout_v7_$S --dump --gate-rollout
done
echo ROLLOUT_V7_DONE
' > /root/harpll_cot_env/b_rollout_v7.log 2>&1 < /dev/null &
echo "rollout v7 queued pid=$!"
