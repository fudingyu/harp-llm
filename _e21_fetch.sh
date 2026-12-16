#!/bin/bash
# E21 回传 + 判读 + 备份(本地执行,链与诊断跑完后)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-/c/Python313/python.exe}"
if ! command -v "$PY" >/dev/null 2>&1; then
  PY="python3"
fi
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
mkdir -p out_calib

echo "=== 1. 链与诊断日志尾部"
$PY vps/vps_run.py --timeout 60 "cd /root/harpll_cot_env && grep -E '^\[e21\] ALLDONE|^\[e21:e21_' e21.log | tail -14; echo '--- diag'; tail -4 diag.log"

echo "=== 2. 远端 md5(权重 + 关键结果)"
$PY vps/vps_run.py --timeout 90 "cd /root/harpll_cot_env && md5sum out_e21/anchor/seed20261113/F0/F0_lora.pt out_calib/e21_e21_orig_deep.json out_calib/e21_e21_orig_parse_deep.json 2>/dev/null"

echo "=== 3. 下载评测 JSON / 文本 / 诊断"
missing=0
dl() { # remote_name local_name
  if ! "$PY" vps/vps_download.py "/root/harpll_cot_env/out_calib/$1" "out_calib/$1" >/dev/null; then
    echo "  ! 缺 $1" >&2; missing=$((missing + 1))
  fi
}
for o in orig rot180 rotfliph; do
  for b in in mid deep; do
    dl "e21_e21_${o}_${b}.json"
  done
done
dl "e21_e21_orig_parse_deep.json"
dl "e21_diag_e21diag_deep.json"
dl "e21_len_audit.txt"
dl "e21_anchor_dist.txt"
dl "e21_smoke.txt"
if [ "$missing" -gt 0 ]; then
  echo "[FAIL] 缺失 ${missing} 个 E21 结果文件,中止后续判读" >&2
  exit 1
fi

echo "=== 4. 本地判读"
"$PY" _e21_read.py

echo "=== 5. 备份 /root/sj-fs/e21 与 e22"
$PY vps/vps_run.py --timeout 300 "mkdir -p /root/sj-fs/e21 /root/sj-fs/e22 && cd /root/harpll_cot_env && cp out_calib/e21_*.json out_calib/e21_*.txt out_calib/e21_*.log out_e21_train.log e21.log diag.log out_e21/anchor/seed20261113/F0/F0_lora.pt out_e21/anchor/seed20261113/F0/meta.json out_e21/anchor/seed20261113/F0/train_log.json /root/sj-fs/e21/ && cp out_calib/e12_*_realign_*.json out_calib/e12_*_realign_*.log realign.log /root/sj-fs/e22/ && ls /root/sj-fs/e21 | wc -l && md5sum /root/sj-fs/e21/F0_lora.pt /root/sj-fs/e21/e21_e21_orig_deep.json && ls /root/sj-fs/e22 | wc -l"

echo "=== 完成。下一步:控制台关机并确认「已暂停计费」"
