#!/bin/bash
# E12b: tie-aware gap 规则(并列 argmin 按模型概率挑),单臂三带
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
echo "[chain] start $(date +%F' '%T)"
python -u _e12_rollout.py --root out_e10/R --tag gaptie --rule gap \
  --tau 0.4 --gap 2 --data-dir data/probe/true --tie-break model --device cuda 2>&1 \
  | grep --line-buffered -E '^\[e12|Traceback|Error'
echo "[chain] ALLDONE $(date +%F' '%T)"
