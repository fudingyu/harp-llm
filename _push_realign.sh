#!/bin/bash
# E22: 上传对齐读出头相关文件 (t1_value.py / o1_cot.py / _e12_rollout.py / _run_realign_check.sh)
# 并在 VPS 上做 py_compile + bash -n + token 对齐 sanity(VPS 需已开机)。
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in harpll/t1_value.py harpll/o1_cot.py _e12_rollout.py _run_realign_check.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_run.py --timeout 180 "cd /root/harpll_cot_env && bash -n _run_realign_check.sh && python -m py_compile harpll/t1_value.py harpll/o1_cot.py _e12_rollout.py && echo PUSH_REALIGN_OK"
