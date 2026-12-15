#!/bin/bash
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in _e13_probe.py _e12_rollout.py _run_fix.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_push_gz.py data/rot_r180 data/rot_r180 2>/dev/null | tail -1 || {
  tar czf _tmp/rot.tgz -C data rot_r180 rot_fliph && $PY vps/vps_upload.py _tmp/rot.tgz /root/harpll_cot_env/rot.tgz | tail -1; }
$PY vps/vps_run.py --timeout 90 "cd /root/harpll_cot_env && ls -d data/rot_* data/probe/notable && wc -l data/rot_*/samples.jsonl data/probe/notable/samples.jsonl | tail -4"
$PY vps/vps_run.py --timeout 100 "cd /root/harpll_cot_env && rm -f fix.log && env -C /root/harpll_cot_env nohup bash _run_fix.sh > fix.log 2>&1 < /dev/null & sleep 4; echo started"
