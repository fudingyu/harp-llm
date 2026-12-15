#!/bin/bash
# E21(路线 B): 上传 train_e21_anchor.py / _e21_anchor_eval.py / _run_e21_anchor.sh
# 并在 VPS 上跑零 GPU 自检(VPS 需要已开机)。
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in harpll/train_e21_anchor.py _e21_anchor_eval.py _run_e21_anchor.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_run.py --timeout 240 "cd /root/harpll_cot_env && bash -n _run_e21_anchor.sh && python -m py_compile harpll/train_e21_anchor.py _e21_anchor_eval.py && HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env python -m harpll.train_e21_anchor --selftest 2>&1 | tail -6"
