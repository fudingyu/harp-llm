#!/bin/bash
# 下一轮:E12b(tie-aware gap) + M50r 基线 + E13 重跑(导头) + 头驱动 rollout
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[chain] start $(date +%F' '%T)"

echo "[chain] === 1/4 E12b tie-aware gap $(date +%T)"
python -u _e12_rollout.py --root out_e10/R --tag gaptie --rule gap \
  --data-dir data/probe/true --tie-break model --device cuda 2>&1 \
  | grep --line-buffered -E '^\[e12|Traceback|Error'

echo "[chain] === 2/4 M50r 基线(无表) $(date +%T)"
python -u _e12_rollout.py --root out_m50r/R --tag m50r --rule none --device cuda 2>&1 \
  | grep --line-buffered -E '^\[e12|Traceback|Error'

echo "[chain] === 3/4 E13 重跑并导出线性头 $(date +%T)"
python -u _e13_probe.py --root out_m50r/R --train-data data/mix_M50 \
  --per-problem 6 --steps 400 --device cuda 2>&1 \
  | grep --line-buffered -E '^\[e13|Traceback|Error'

echo "[chain] === 4/4 头驱动 rollout $(date +%T)"
python -u _e12_rollout.py --root out_m50r/R --tag head --rule none \
  --head out_calib/e13_head_lin.pt --device cuda 2>&1 \
  | grep --line-buffered -E '^\[e12|Traceback|Error'

echo "[chain] ALLDONE $(date +%F' '%T)"
