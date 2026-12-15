#!/bin/bash
# 夜间串行大链: v8 评测 → v6/v7 rollout → ranker → 463。训练已结束, 无需等待。
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
set -x
python -m harpll.cot_eval_extra --root out_v8 --cond F0 --data data/pilot_v8 \
  --seeds 20261113,20261114,20261115 --splits ood_len --families T1 \
  --max-new 640 --gen-batch 16 --diag --out out_v8_extra/extra_len640.json
python -m harpll.cot_eval_extra --root out_v8 --cond F0 --data data/pilot_v8 \
  --seeds 20261113,20261114,20261115 --splits ood_len \
  --max-new 320 --gen-batch 16 --out out_v8_extra/extra_len320.json
python -m harpll.cot_eval_extra --root out_v8 --cond F0 --data data/pilot_v8 \
  --seeds 20261113,20261114,20261115 --splits ood_style,ood_domain \
  --max-new 220 --gen-batch 16 --out out_v8_extra/extra_style.json
for S in 20261113 20261114 20261115; do
python -m harpll.t1_value filter --root out_v6 --data data/pilot_v5 --seed $S \
  --splits ood_len,ood_comp --dir out_t1_rollout_v6_$S --dump --gate-rollout
done
for S in 20261113 20261114 20261115; do
python -m harpll.t1_value filter --root out_v7 --data data/pilot_v5 --seed $S \
  --splits iid_val,iid_test,counterfactual,ood_style --dir out_t1_rollout_v7_rest_$S --dump --gate-rollout
done
for S in 20261113 20261114 20261115; do
python -m harpll.t1_ranker extract --root out_v5 --data data/pilot_v5 --seed $S --dir out_t1_ranker
done
python -m harpll.t1_ranker train --dir out_t1_ranker --seeds 20261113,20261114,20261115
python -m harpll.t1_ranker filter --root out_v5 --data data/pilot_v5 --seed 20261113 \
  --splits ood_len --dir out_t1_ranker --dump
python -m harpll.t1_value filter --root out_v5_f0_463 --data data/pilot_v5 --seed 20261113 \
  --splits ood_len,ood_comp --dir out_t1_rollout_463 --dump --gate-rollout
echo NIGHT_DONE
' > /root/harpll_cot_env/b_night.log 2>&1 < /dev/null &
echo "night chain queued pid=$!"
