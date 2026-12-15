#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
while ! grep -q V8ROLLOUT_DONE /root/harpll_cot_env/b_v8_rollout.log 2>/dev/null; do sleep 30; done
set -x
python -m harpll.t1_ranker filter --root out_v5 --data data/pilot_v5 --seed 20261113 \
  --splits ood_len --dir out_t1_ranker_l1 --dump
python -m harpll.t1_ranker filter --root out_v5 --data data/pilot_v5 --seed 20261113 \
  --splits ood_len --dir out_t1_ranker_l2 --dump --l2
echo RPILOTS_DONE
' > /root/harpll_cot_env/b_ranker_pilots.log 2>&1 < /dev/null &
echo "ranker pilots queued pid=$!"
