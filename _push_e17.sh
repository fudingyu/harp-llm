#!/bin/bash
set -eu
cd "$(dirname "$0")"
PY=/c/Python313/python.exe
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
for f in harpll/render_grid2d.py harpll/o1_cot.py harpll/t1_value.py _e12_rollout.py _e17_make_grid2d.py _e17_merge.py _e17_check.py _smoke_gate.py _run_e17.sh; do
  $PY vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done
$PY vps/vps_run.py --timeout 120 "cd /root/harpll_cot_env && bash -n _run_e17.sh && python -m py_compile harpll/render_grid2d.py _e17_check.py && python -c 'from harpll.render_grid2d import grid_text; print(\"grid2d ok\")' && ls -d data/mix_M50_d4"
$PY vps/vps_run.py --timeout 100 "cd /root/harpll_cot_env && rm -f e17.log && env -C /root/harpll_cot_env nohup bash _run_e17.sh > e17.log 2>&1 < /dev/null & sleep 6; echo started; tail -3 e17.log"
