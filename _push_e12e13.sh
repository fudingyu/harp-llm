#!/bin/bash
# 上传 E12/E13 脚本 + 预检 + 后台启动链(本地执行,需 VPS 已开机)
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
echo "=== 1. 上传脚本"
for f in _e12_rollout.py _e13_probe.py _run_e12e13.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f"
done
echo "=== 2. 预检(权重/数据/显卡)"
$PY vps/vps_run.py --timeout 180 \
  "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" \
  "cd /root/harpll_cot_env && ls -l out_e10/R/seed20261113/F0/F0_lora.pt out_m50r/R/seed20261113/F0/F0_lora.pt data/mix_M50/samples.jsonl"
echo "=== 3. 后台启动"
$PY vps/vps_run.py --timeout 120 \
  "cd /root/harpll_cot_env && rm -f e12e13.log && env -C /root/harpll_cot_env nohup bash _run_e12e13.sh > e12e13.log 2>&1 < /dev/null & sleep 5; head -8 e12e13.log"
echo "=== 监视: $PY vps/vps_run.py 'grep -E \"^\\[chain\\]|^\\[e12|^\\[e13\" /root/harpll_cot_env/e12e13.log | tail -10'"
