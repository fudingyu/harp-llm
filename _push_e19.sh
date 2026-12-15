#!/bin/bash
# 上传 E19 检查与运行脚本,并在 VPS 跑 Qwen3 tokenizer 下的 2D 等宽/长度检查。
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in _e19_check.py _run_e19.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_run.py --timeout 60 "cd /root/harpll_cot_env && bash -n _run_e19.sh && ls -d model/Qwen3-0.6B-hf && echo model_ok"
$PY vps/vps_run.py --timeout 300 "cd /root/harpll_cot_env && python _e19_check.py data/mix_M50_d4_g2d /root/harpll_cot_env/model/Qwen3-0.6B-hf 2048 2>&1 | tee out_calib/e19_check.txt"
