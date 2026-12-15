#!/bin/bash
# ① 合法过滤协议补全谱系: counterfactual + ood_style 两个尚未覆盖的 T1 split。
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
set -x
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 --seed 20261113 \
  --splits counterfactual,ood_style --dir out_t1_value_rest_s13 --dump
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 --seed 20261114 \
  --splits counterfactual,ood_style --dir out_t1_value_rest_s14 --dump
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 --seed 20261115 \
  --splits counterfactual,ood_style --dir out_t1_value_rest_s15 --dump
echo FILTER_REST_DONE
' > /root/harpll_cot_env/b_filter_rest.log 2>&1 < /dev/null &
echo "filter rest queued pid=$!"
