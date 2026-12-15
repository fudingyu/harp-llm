#!/bin/bash
# 实验 10a 自由运行:true 与 notable 各三带
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf

for v in true notable; do
  if [ -f "out_calib/s12_e10a_${v}_deep.json" ]; then
    echo "[run] skip free $v (已存在)"
    continue
  fi
  echo "[run] === free $v $(date +%T)"
  python -u _e10_free_run.py --data "data/probe/$v" --tag "$v" --device cuda 2>&1
  echo "[run] === free $v done $(date +%T)"
done

echo "[run] FREEALLDONE $(date +%T)"
