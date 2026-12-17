#!/bin/bash
# Stage 1 (S1-REC) 上传与 VPS 预检脚本（零 GPU 自检）
set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON:-/c/Python313/python.exe}"
if ! command -v "$PY" >/dev/null 2>&1; then
  PY="python3"
fi
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"

for f in harpll/stage1_grid.py harpll/stage1_rec_model.py harpll/train_stage1_rec.py \
         tests/test_stage1_rec.py _run_stage1_rec.sh; do
  "$PY" vps/vps_upload.py "$f" "/root/harpll_cot_env/$f" | tail -1
done

"$PY" vps/vps_run.py --timeout 300 "cd /root/harpll_cot_env && export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env && bash -n _run_stage1_rec.sh && python -m py_compile harpll/stage1_grid.py harpll/stage1_rec_model.py harpll/train_stage1_rec.py && echo S1_COMPILE_OK && python -m pytest -q tests/test_stage1_rec.py && python -m harpll.stage1_grid --selftest && python -m harpll.stage1_rec_model --selftest && python -m harpll.train_stage1_rec --selftest"
