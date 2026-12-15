#!/bin/bash
# 学习式重排链: 等 v6/v7rest 链的 DONE 标记后串行执行(抽取×3 seed→训练→s13 pilot)。
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
while ! grep -q V6V7REST_DONE /root/harpll_cot_env/b_v6_v7rest.log 2>/dev/null; do sleep 30; done
set -x
for S in 20261113 20261114 20261115; do
python -m harpll.t1_ranker extract --root out_v5 --data data/pilot_v5 --seed $S --dir out_t1_ranker
done
python -m harpll.t1_ranker train --dir out_t1_ranker --seeds 20261113,20261114,20261115
python -m harpll.t1_ranker filter --root out_v5 --data data/pilot_v5 --seed 20261113 \
  --splits ood_len --dir out_t1_ranker --dump
echo RANKER_DONE
' > /root/harpll_cot_env/b_ranker.log 2>&1 < /dev/null &
echo "ranker chain queued pid=$!"
