#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf

while [ "$(ls /root/harpll_cot_env/out_v8t4/seed*/F0/eval.json 2>/dev/null | wc -l)" -lt 3 ]; do
  sleep 60
done
echo "TRAIN_DONE: 3 seeds eval.json present"

python -m harpll.cot_eval_extra --root out_v8t4 --cond F0 --data data/pilot_v8t4 \
  --seeds 20261113,20261114,20261115 --splits ood_len --families T1 \
  --max-new 640 --gen-batch 16 --diag --out out_v8t4_extra/extra_len640.json &
P1=$!
python -m harpll.cot_eval_extra --root out_v8t4 --cond F0 --data data/pilot_v8t4 \
  --seeds 20261113,20261114,20261115 --splits ood_style --families T1 \
  --max-new 220 --gen-batch 16 --out out_v8t4_extra/extra_style.json &
P2=$!
wait $P1 $P2
echo "GEN_EVALS_DONE"

for S in 20261113 20261114 20261115; do
python -m harpll.t1_value filter --root out_v8t4 --data data/pilot_v8t4 --seed $S \
  --splits ood_len,ood_comp --dir out_v8t4_rollout_$S --dump --gate-rollout &
done
wait
echo "V8T4_EVAL_DONE"
