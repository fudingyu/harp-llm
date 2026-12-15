#!/bin/bash
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in harpll/gen_d4_aug.py _e12_rollout.py _e16_check.py _run_e16.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_run.py --timeout 90 "cd /root/harpll_cot_env && bash -n _run_e16.sh && python -m py_compile _e16_check.py && ls -d data/mix_M50 data/rot_r180 data/rot_fliph data/probe/notable && nvidia-smi --query-gpu=memory.used --format=csv,noheader"
$PY vps/vps_run.py --timeout 100 "cd /root/harpll_cot_env && rm -f e16.log && env -C /root/harpll_cot_env nohup bash _run_e16.sh > e16.log 2>&1 < /dev/null & sleep 5; echo started"
