#!/bin/bash
# E20: 上传 train_e20_reg.py / 更新后的 _e12_rollout.py(--head-hidden/无 mu-std) / _run_e20.sh
# 并在 VPS 上跑零 GPU 自检(VPS 需要已开机)。
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in harpll/train_e20_reg.py _e12_rollout.py _run_e20.sh _e20_read.py; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_run.py --timeout 180 "cd /root/harpll_cot_env && bash -n _run_e20.sh && python -m py_compile harpll/train_e20_reg.py _e12_rollout.py && HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env python -m harpll.train_e20_reg --selftest 2>&1 | tail -6"
