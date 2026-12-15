#!/bin/bash
# A3: v7 三种子 ood_len 补测(T1 640 主口径 + 全 split 320 对照)。
# 等训练进程退出后串行执行,避免与训练争显存。
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
while pgrep -f 'harpll.o1_cot' > /dev/null; do sleep 20; done
nohup bash -c '
python -m harpll.cot_eval_extra --root out_v7 --cond F0 --data data/pilot_v7 \
  --seeds 20261113,20261114,20261115 --splits ood_len --families T1 \
  --max-new 640 --gen-batch 16 --diag --out out_v7_extra/extra_len640.json
python -m harpll.cot_eval_extra --root out_v7 --cond F0 --data data/pilot_v7 \
  --seeds 20261113,20261114,20261115 --splits ood_len \
  --max-new 320 --gen-batch 16 --out out_v7_extra/extra_len320.json
python -m harpll.cot_eval_extra --root out_v7 --cond F0 --data data/pilot_v7 \
  --seeds 20261113,20261114,20261115 --splits ood_style,ood_domain \
  --max-new 220 --gen-batch 16 --out out_v7_extra/extra_style.json
echo A3_LEN_DONE
' > /root/harpll_cot_env/a3_len.log 2>&1 < /dev/null &
echo "A3 queued pid=$!"
