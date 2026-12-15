#!/bin/bash
# 上传 E18-ce-margin 所需:更新后的 train_e18_soft.py(--soft-target)+ _run_e18ce.sh;跑自检。
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in harpll/train_e18_soft.py _run_e18ce.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_run.py --timeout 150 "cd /root/harpll_cot_env && bash -n _run_e18ce.sh && python -m py_compile harpll/train_e18_soft.py && HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env python -m harpll.train_e18_soft --selftest"
