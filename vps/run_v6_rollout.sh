#!/bin/bash
# 等 v8 训练+评测链全部退出后再跑(避免 GPU 争用)。
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
while pgrep -f "harpll.o1_cot" > /dev/null || pgrep -f "harpll.cot_eval_extra" > /dev/null; do sleep 30; done
set -x
for S in 20261113 20261114 20261115; do
python -m harpll.t1_value filter --root out_v6 --data data/pilot_v5 --seed $S \
  --splits ood_len,ood_comp --dir out_t1_rollout_v6_$S --dump --gate-rollout
done
for S in 20261113 20261114 20261115; do
python -m harpll.t1_value filter --root out_v7 --data data/pilot_v5 --seed $S \
  --splits iid_val,iid_test,counterfactual,ood_style --dir out_t1_rollout_v7_rest_$S --dump --gate-rollout
done
echo V6V7REST_DONE
' > /root/harpll_cot_env/b_v6_v7rest.log 2>&1 < /dev/null &
echo "v6/v7rest queued pid=$!"
