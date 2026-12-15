#!/bin/bash
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in _e12_rollout.py _e13_probe.py _run_next.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f"
done
$PY vps/vps_run.py --timeout 120 "nvidia-smi --query-gpu=name,memory.used --format=csv,noheader; cd /root/harpll_cot_env && ls -l out_e10/R/seed20261113/F0/F0_lora.pt out_m50r/R/seed20261113/F0/F0_lora.pt data/probe/true/samples.jsonl | awk '{print \$5,\$9}'"
$PY vps/vps_run.py --timeout 100 "cd /root/harpll_cot_env && rm -f next.log && env -C /root/harpll_cot_env nohup bash _run_next.sh > next.log 2>&1 < /dev/null & sleep 4; echo started"
