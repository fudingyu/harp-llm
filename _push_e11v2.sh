#!/bin/bash
# 上传 E11-v2 改动文件 + 编译检查(零 GPU)。不启动训练。
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in harpll/loopdepth.py harpll/train_e11_loop.py _e11_loop_eval.py _run_e11v2.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_run.py --timeout 120 "cd /root/harpll_cot_env && bash -n _run_e11v2.sh && python -m py_compile harpll/loopdepth.py harpll/train_e11_loop.py _e11_loop_eval.py && python -c 'import json; recs=[json.loads(l) for l in open(\"data/mix_M50_d4_g2d/samples.jsonl\",encoding=\"utf-8\")]; t=[r for r in recs if r.get(\"family\")==\"T1\" and r.get(\"split_role\")==\"train\"]; print(\"T1 train\", len(t), \"with grid2d\", sum(\"nl_grid2d\" in r[\"views\"] for r in t))'"
