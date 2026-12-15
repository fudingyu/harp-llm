#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
set -x
for S in 20261113 20261114 20261115; do
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 --seed $S \
  --splits iid_val,iid_test,counterfactual,ood_style --dir out_t1_rollout_rest_$S --dump --gate-rollout
done
echo ROLLOUT_REST_DONE
' > /root/harpll_cot_env/b_rollout_rest.log 2>&1 < /dev/null &
echo "rollout rest queued pid=$!"
