#!/bin/bash
# E11-v2 回传 + 判读 + 备份(本地执行,链跑完后)
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
mkdir -p out_calib out_e11v2_dl

echo "=== 1. 链日志尾部"
$PY vps/vps_run.py --timeout 60 "grep -E '^\[chain\]' /root/harpll_cot_env/e11v2.log | tail -12"
$PY vps/vps_run.py --timeout 60 "grep -E '^\[(qf|free):e11v2' /root/harpll_cot_env/e11v2.log | tail -26"

echo "=== 2. 远端清单与 md5"
$PY vps/vps_run.py --timeout 90 "cd /root/harpll_cot_env && ls out_calib/e11_e11v2*.json | wc -l; md5sum out_calib/e11_e11v2_summary.json out_e11v2/A/seed20261113/F0/F0_lora.pt"

echo "=== 3. 下载 24+1 个 JSON"
for band in in mid deep; do
  for k in 1 2 3 4; do
    for mode in qf free; do
      $PY vps/vps_download.py "/root/harpll_cot_env/out_calib/e11_e11v2_${mode}_${band}_K${k}.json" "out_calib/e11_e11v2_${mode}_${band}_K${k}.json" >/dev/null || echo "  ! 缺 ${mode}_${band}_K${k}"
    done
  done
done
$PY vps/vps_download.py /root/harpll_cot_env/out_calib/e11_e11v2_summary.json out_calib/e11_e11v2_summary.json 2>&1 | tail -1

echo "=== 4. 本地判读"
python _e11v2_read.py --dir out_calib

echo "=== 5. 网盘备份"
$PY vps/vps_run.py --timeout 240 "mkdir -p /root/sj-fs/e11v2 && cd /root/harpll_cot_env && cp out_calib/e11_e11v2_*.json out_e11v2_train.log out_e11v2_smoke.log out_e11v2_eval.log e11v2.log /root/sj-fs/e11v2/ && cp out_e11v2/A/seed20261113/F0/F0_lora.pt /root/sj-fs/e11v2/F0_lora.pt && ls -l /root/sj-fs/e11v2 | tail -8 && md5sum /root/sj-fs/e11v2/F0_lora.pt"

echo "=== 完成。"
