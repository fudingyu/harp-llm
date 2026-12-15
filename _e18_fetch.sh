#!/bin/bash
# E18 回传 + 备份 + 关机前准备(本地执行,链跑完后)
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
mkdir -p out_calib

echo "=== 1. 链日志尾部"
$PY vps/vps_run.py --timeout 60 "grep -E '^\[chain\]' /root/harpll_cot_env/e18.log | tail -25"

echo "=== 2. 远端清单与 md5"
$PY vps/vps_run.py --timeout 90 "cd /root/harpll_cot_env && ls -l out_calib/e12_e18soft_*.json out_calib/e12_e18margin_*.json out_calib/e18_*_smoke.txt out_e18/soft/seed20261113/F0/F0_lora.pt out_e18/margin/seed20261113/F0/F0_lora.pt 2>&1 | awk '{print \$5, \$9}'; md5sum out_calib/e12_e18*.json"

echo "=== 3. 下载 JSON"
for arm in soft margin; do
  for b in in mid deep; do
    $PY vps/vps_download.py "/root/harpll_cot_env/out_calib/e12_e18${arm}_${b}.json" "out_calib/e12_e18${arm}_${b}.json" || echo "  ! 缺 e12_e18${arm}_${b}"
  done
done

echo "=== 4. 本地判读"
python _e18_read.py

echo "=== 5. 网盘备份"
$PY vps/vps_run.py --timeout 240 "mkdir -p /root/sj-fs/e18 && cd /root/harpll_cot_env && cp out_calib/e12_e18soft_*.json out_calib/e12_e18margin_*.json out_calib/e18_*_smoke.txt out_e18_soft.log out_e18_margin.log e18.log /root/sj-fs/e18/ && cp out_e18/soft/seed20261113/F0/F0_lora.pt /root/sj-fs/e18/soft_lora.pt && cp out_e18/margin/seed20261113/F0/F0_lora.pt /root/sj-fs/e18/margin_lora.pt && ls -l /root/sj-fs/e18 | tail -25 && md5sum /root/sj-fs/e18/*.pt"

echo "=== 完成。下一步:若不再跑(E11-v2),在算家云控制台关机并确认「已暂停计费」"
