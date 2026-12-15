#!/bin/bash
# 实验 10a 第一段:只跑主判读必需的两条(true / amp99),先定 ②/③
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf

for v in true amp99; do
  if [ -f "out_calib/probe_$v.json" ]; then
    echo "[run] skip $v (已存在)"
    continue
  fi
  echo "[run] === probe $v $(date +%T)"
  python -u _e10_probe_run.py --data "data/probe/$v" --tag "$v" --device cuda 2>&1 \
    | grep -E '\[probe:|Traceback|Error|error'
  echo "[run] === probe $v done $(date +%T)"
done

echo "[run] ALLDONE $(date +%T)"
