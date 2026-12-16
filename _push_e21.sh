#!/bin/bash
# E21 预检 + 上传自检: 上传全部 E21/E22 文件, 在 VPS 跑 py_compile、selftest、长度审计与锚点值分布
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in harpll/train_e21_anchor.py _e21_anchor_eval.py _run_e21_anchor.sh _e21_anchor_dist.py _e21_anchor_diag.py \
         harpll/t1_value.py harpll/o1_cot.py _e12_rollout.py _run_realign_check.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_run.py --timeout 420 "cd /root/harpll_cot_env && export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env && export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf && bash -n _run_e21_anchor.sh _run_realign_check.sh && python -m py_compile harpll/train_e21_anchor.py _e21_anchor_eval.py _e21_anchor_dist.py _e21_anchor_diag.py harpll/t1_value.py harpll/o1_cot.py _e12_rollout.py && echo COMPILE_OK && python -m harpll.train_e21_anchor --selftest 2>&1 | tail -4 && python -m harpll.train_e21_anchor --audit-len --data data/mix_M50_d4_g2d --view nl_grid2d --ctx 3072 2>&1 | tee out_calib/e21_len_audit.txt && python _e21_anchor_dist.py data/mix_M50_d4_g2d 2>&1 | tee out_calib/e21_anchor_dist.txt"
