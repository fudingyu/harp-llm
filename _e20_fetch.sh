#!/bin/bash
# E20 回传 + 判读 + 备份
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
mkdir -p out_calib

echo "=== 1. 链日志尾部"
$PY vps/vps_run.py --timeout 60 "grep -E '^\[chain\]' /root/harpll_cot_env/e20.log | tail -10"
$PY vps/vps_run.py --timeout 60 "cd /root/harpll_cot_env && ls out_calib/e12_e20_*.json out_calib/e11_e20qf*.json 2>/dev/null | wc -l; ls out_calib/e11_e20qf* 2>/dev/null"

echo "=== 2. md5"
$PY vps/vps_run.py --timeout 90 "cd /root/harpll_cot_env && md5sum out_e20/R/seed20261113/F0/F0_lora.pt out_e20/R/seed20261113/F0/F0_reg_head.pt"

echo "=== 3. 下载 e12_e20_*.json(18)"
for head in lm reg; do
  for o in orig rot180 rotfliph; do
    for b in in mid deep; do
      $PY vps/vps_download.py "/root/harpll_cot_env/out_calib/e12_e20_${head}_${o}_${b}.json" "out_calib/e12_e20_${head}_${o}_${b}.json" >/dev/null || echo "  ! 缺 e12_e20_${head}_${o}_${b}"
    done
  done
done
for f in e11_e20qf_qf_deep_K1.json e11_e20qf_summary.json; do
  $PY vps/vps_download.py "/root/harpll_cot_env/out_calib/$f" "out_calib/$f" >/dev/null || echo "  ! 缺 $f"
done
$PY vps/vps_download.py /root/harpll_cot_env/out_calib/e20_smoke.txt out_calib/e20_smoke.txt >/dev/null || echo "  ! 缺 e20_smoke"

echo "=== 4. 本地判读"
python _e20_read.py

echo "=== 5. 网盘备份"
$PY vps/vps_run.py --timeout 300 "mkdir -p /root/sj-fs/e20 && cd /root/harpll_cot_env && cp out_calib/e12_e20_*.json out_calib/e11_e20qf*.json out_calib/e20_smoke.txt out_e20_train.log e20.log out_e20/R/seed20261113/F0/F0_lora.pt out_e20/R/seed20261113/F0/F0_reg_head.pt /root/sj-fs/e20/ && ls -l /root/sj-fs/e20 | tail -8 && md5sum /root/sj-fs/e20/F0_lora.pt /root/sj-fs/e20/F0_reg_head.pt"

echo "=== 完成。"
