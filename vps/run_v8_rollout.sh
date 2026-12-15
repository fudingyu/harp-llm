#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
while ! grep -q NIGHT_DONE /root/harpll_cot_env/b_night.log 2>/dev/null; do sleep 30; done
set -x
for S in 20261113 20261114 20261115; do
python -m harpll.t1_value filter --root out_v8 --data data/pilot_v5 --seed $S \
  --splits ood_len,ood_comp --dir out_t1_rollout_v8_$S --dump --gate-rollout
done
echo V8ROLLOUT_DONE
' > /root/harpll_cot_env/b_v8_rollout.log 2>&1 < /dev/null &
echo "v8 rollout queued pid=$!"
