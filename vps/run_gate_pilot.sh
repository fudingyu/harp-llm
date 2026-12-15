#!/bin/bash
# ③ 曼哈顿门控 pilot: s13, 4 split
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
set -x
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 --seed 20261113 \
  --splits iid_test,ood_comp,ood_len,ood_style --dir out_t1_gate_s13 --dump --gate-manh
echo GATE_PILOT_DONE
' > /root/harpll_cot_env/b_gate_pilot.log 2>&1 < /dev/null &
echo "gate pilot queued pid=$!"
