#!/bin/bash
# v8 A3 式评测: 等待循环在 nohup 内部, 前台立即返回。
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
while pgrep -f "harpll.o1_cot" > /dev/null; do sleep 20; done
python -m harpll.cot_eval_extra --root out_v8 --cond F0 --data data/pilot_v8 \
  --seeds 20261113,20261114,20261115 --splits ood_len --families T1 \
  --max-new 640 --gen-batch 16 --diag --out out_v8_extra/extra_len640.json
python -m harpll.cot_eval_extra --root out_v8 --cond F0 --data data/pilot_v8 \
  --seeds 20261113,20261114,20261115 --splits ood_len \
  --max-new 320 --gen-batch 16 --out out_v8_extra/extra_len320.json
python -m harpll.cot_eval_extra --root out_v8 --cond F0 --data data/pilot_v8 \
  --seeds 20261113,20261114,20261115 --splits ood_style,ood_domain \
  --max-new 220 --gen-batch 16 --out out_v8_extra/extra_style.json
echo V8_EVAL_DONE
' > /root/harpll_cot_env/v8_eval.log 2>&1 < /dev/null &
echo "v8 eval queued pid=$!"
