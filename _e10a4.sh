#!/bin/bash
# 实验 10a 第三轮:补齐冻结协议剩余的 6 个探针变体
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf

for v in const0 plus7 notable amp9 amp99S amp99L; do
  if [ -f "out_calib/probe_$v.json" ]; then
    echo "[run] skip $v (已存在)"
    continue
  fi
  echo "[run] === probe $v $(date +%T)"
  python -u _e10_probe_run.py --data "data/probe/$v" --tag "$v" --device cuda 2>&1
  echo "[run] === probe $v done $(date +%T)"
done

echo "[run] ALLDONE $(date +%T)"
