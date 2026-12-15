#!/bin/bash
# E17 回传 + 备份(本地执行,链跑完后)
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
mkdir -p out_calib

echo "=== 1. 链日志尾部"
$PY vps/vps_run.py --timeout 60 "grep -E '^\[chain\]' /root/harpll_cot_env/e17.log | tail -15"

echo "=== 2. 远端清单与 md5"
$PY vps/vps_run.py --timeout 90 "cd /root/harpll_cot_env && ls -l out_calib/e12_e17_*.json out_calib/e17_smoke.txt out_e17/R/seed20261113/F0/F0_lora.pt 2>&1 | awk '{print \$5, \$9}'; md5sum out_calib/e12_e17_*.json out_e17/R/seed20261113/F0/F0_lora.pt"

echo "=== 3. 下载 JSON"
for o in orig rot180 rotfliph; do
  for b in in mid deep; do
    $PY vps/vps_download.py "/root/harpll_cot_env/out_calib/e12_e17_${o}_${b}.json" "out_calib/e12_e17_${o}_${b}.json" || echo "  ! 缺 e12_e17_${o}_${b}"
  done
done

echo "=== 4. 本地判读"
python _e17_read.py

echo "=== 5. 网盘备份(关机前必须做完;E17 后接着跑 E18,故此轮不关机)"
$PY vps/vps_run.py --timeout 180 "mkdir -p /root/sj-fs/e17 && cd /root/harpll_cot_env && cp out_calib/e12_e17_*.json out_calib/e17_smoke.txt out_e17_train.log e17.log /root/sj-fs/e17/ && cp out_e17/R/seed20261113/F0/F0_lora.pt /root/sj-fs/e17/ && ls -l /root/sj-fs/e17 && md5sum /root/sj-fs/e17/F0_lora.pt"

echo "=== 完成。E17 收尾(回传+备份);接着启动 E18"
