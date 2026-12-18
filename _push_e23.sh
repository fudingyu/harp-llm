#!/bin/bash
# E23: 上传训练/评测脚本,并在 VPS 上跑零 GPU 自检(VPS 需已开机)
# 多台实例开机时,用 VPS_SERVER_INDEX 指定序号,并用 hostname 核对。
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in harpll/train_e23_fft.py harpll/train_e18_soft.py harpll/soft_target.py \
         harpll/render_grid2d.py harpll/t1_value.py _e12_rollout.py _run_e23.sh; do
  "$PY" vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
"$PY" vps/vps_run.py --timeout 180 "hostname; cd /root/harpll_cot_env && export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env && export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf && bash -n _run_e23.sh && python -m py_compile harpll/train_e23_fft.py harpll/t1_value.py _e12_rollout.py && python -m harpll.train_e23_fft --selftest && ls -d data/mix_M50_d4_g2d data/e17_eval_orig data/e17_eval_rot180 data/e17_eval_rotfliph && echo PUSH_E23_OK"
