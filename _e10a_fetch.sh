#!/bin/bash
# 实验 10a 回传 + 备份(本地执行,链跑完后)
# 用法: bash _e10a_fetch.sh
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
mkdir -p out_calib

echo "=== 1. 链日志尾部"
$PY vps/vps_run.py --timeout 60 "grep -E '^\[chain\]' /root/harpll_cot_env/e10a_chain.log | tail -20"

echo "=== 2. 远端清单与 md5"
$PY vps/vps_run.py --timeout 90 \
  "cd /root/harpll_cot_env/out_calib && ls -l probe_*.json s12_e10a_*.json 2>/dev/null | awk '{print \$5, \$9}'" \
  "cd /root/harpll_cot_env/out_calib && md5sum probe_*.json s12_e10a_*.json 2>/dev/null"

echo "=== 3. 下载"
for v in true notable shuffled plus7 amp9 amp99 amp99S rowshift1 colshift1 rot180 const0 amp99L; do
  $PY vps/vps_download.py "/root/harpll_cot_env/out_calib/probe_$v.json" "out_calib/probe_$v.json" || echo "  ! 缺 probe_$v"
done
for v in true notable shuffled amp99; do
  for b in in mid deep; do
    $PY vps/vps_download.py "/root/harpll_cot_env/out_calib/s12_e10a_${v}_${b}.json" "out_calib/s12_e10a_${v}_${b}.json" || echo "  ! 缺 s12_e10a_${v}_${b}"
  done
done

echo "=== 4. 本地判读"
python _e10a_read.py --probe-dir out_calib --data "C:/MyData/Development/AutoClaw/harp-recheck/e10probe/true"

echo "=== 5. 网盘备份(关机前必须做完)"
$PY vps/vps_run.py --timeout 180 \
  "mkdir -p /root/sj-fs/backup_20261212 && cd /root/harpll_cot_env && tar czf /root/sj-fs/backup_20261212/e10a_artifacts.tar.gz out_calib/probe_*.json out_calib/s12_e10a_*.json e10a_chain.log _e10_probe_run.py _e10a_chain.sh 2>&1 | tail -2; ls -l /root/sj-fs/backup_20261212/e10a_artifacts.tar.gz; md5sum /root/sj-fs/backup_20261212/e10a_artifacts.tar.gz"

echo "=== 完成。下一步:在算家云控制台关机,并确认「已暂停计费」"
