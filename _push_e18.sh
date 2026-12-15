#!/bin/bash
# 上传 E18 训练器并做 VPS 侧离线自检(零 GPU);不启动训练。
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in harpll/soft_target.py harpll/train_e18_soft.py _run_e18.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_run.py --timeout 150 "cd /root/harpll_cot_env && bash -n _run_e18.sh && python -m py_compile harpll/train_e18_soft.py harpll/soft_target.py && HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env python -m harpll.train_e18_soft --selftest"
