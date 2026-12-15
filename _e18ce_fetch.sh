#!/bin/bash
# E18-ce-margin 回传 + 判读 + 备份(本地执行,链跑完后)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-/c/Python313/python.exe}"
if ! command -v "$PY" >/dev/null 2>&1; then
  PY="python3"
fi
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
mkdir -p out_calib

echo "=== 1. 链日志尾部"
$PY vps/vps_run.py --timeout 60 "grep -E '^\[chain\]|^\[e12' /root/harpll_cot_env/e18ce.log | tail -20"

echo "=== 2. 远端 md5"
$PY vps/vps_run.py --timeout 90 "cd /root/harpll_cot_env && md5sum out_calib/e12_e18cemargin*.json out_e18/cemargin/seed20261113/F0/F0_lora.pt"

echo "=== 3. 下载 9 JSON"
missing=0
for o in "" "_rot180" "_rotfliph"; do
  for b in in mid deep; do
    if ! "$PY" vps/vps_download.py "/root/harpll_cot_env/out_calib/e12_e18cemargin${o}_${b}.json" "out_calib/e12_e18cemargin${o}_${b}.json" >/dev/null; then
      echo "  ! 缺 e18cemargin${o}_${b}" >&2
      missing=$((missing + 1))
    fi
  done
done
if [ "$missing" -gt 0 ]; then
  echo "[FAIL] 缺失 ${missing} 个评测 JSON, 中止后续判读" >&2
  exit 1
fi

echo "=== 4. 本地判读"
python _e18ce_read.py

echo "=== 5. 网盘备份"
$PY vps/vps_run.py --timeout 240 "mkdir -p /root/sj-fs/e18ce && cd /root/harpll_cot_env && cp out_calib/e12_e18cemargin*.json out_calib/e18_cemargin_smoke.txt out_e18_cemargin.log e18ce.log /root/sj-fs/e18ce/ && cp out_e18/cemargin/seed20261113/F0/F0_lora.pt /root/sj-fs/e18ce/F0_lora.pt && ls -l /root/sj-fs/e18ce | tail -4 && md5sum /root/sj-fs/e18ce/F0_lora.pt"

echo "=== 完成。下一步:控制台关机并确认「已暂停计费」"
