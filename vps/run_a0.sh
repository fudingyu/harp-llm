#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup python -m harpll.cot_eval_extra --root out_v5 --cond F0 \
  --data data/pilot_v5 --seeds 20261113,20261114,20261115 \
  --splits ood_len --families T1 --max-new 640 --gen-batch 8 --diag \
  --out out_v5_extra/extra_len640.json \
  > /root/harpll_cot_env/a0_640.log 2>&1 < /dev/null &
echo "started pid=$!"
