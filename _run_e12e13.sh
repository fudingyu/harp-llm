#!/bin/bash
# E12(读出规则 rollout,4 臂)+ E13-lite(同 h 上两种读出的头)顺序执行
# 启动:env -C /root/harpll_cot_env nohup bash _run_e12e13.sh > e12e13.log 2>&1 < /dev/null &
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONIOENCODING=utf-8

echo "[chain] start $(date +%F' '%T)"
for f in out_e10/R/seed20261113/F0/F0_lora.pt out_m50r/R/seed20261113/F0/F0_lora.pt; do
  if [ -f "$f" ]; then echo "[chain] OK $f"; else echo "[chain] MISSING $f"; exit 3; fi
done
[ -f data/mix_M50/samples.jsonl ] && echo "[chain] OK data/mix_M50" || { echo "[chain] MISSING mix_M50"; exit 3; }

# ---- E12:四臂(共用一批逐状态落盘,规则在推理时生效)----
for rule in none r gap beta; do
  if [ -f "out_calib/e12_${rule}_deep.json" ]; then echo "[chain] skip E12 $rule"; continue; fi
  echo "[chain] === E12 $rule $(date +%T)"
  python -u _e12_rollout.py --root out_e10/R --tag "$rule" --rule "$rule" \
    --tau 0.4 --gap 2 --beta 3 --data-dir data/probe/true --device cuda 2>&1 \
    | grep --line-buffered -E '^\[e12|Traceback|Error'
done

# ---- E13-lite:同一批 h 上比较 cls 与 reg+argmin ----
if [ -f "out_calib/e13_probe.json" ]; then
  echo "[chain] skip E13 (已存在)"
else
  echo "[chain] === E13 probe $(date +%T)"
  python -u _e13_probe.py --root out_m50r/R --train-data data/mix_M50 \
    --per-problem 6 --steps 400 --device cuda 2>&1 \
    | grep --line-buffered -E '^\[e13|Traceback|Error'
fi

echo "[chain] ALLDONE $(date +%F' '%T)"
