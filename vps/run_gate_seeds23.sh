#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
set -x
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 --seed 20261114 \
  --splits iid_test,ood_comp,ood_len,ood_style --dir out_t1_gate_s14 --dump --gate-manh
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 --seed 20261115 \
  --splits iid_test,ood_comp,ood_len,ood_style --dir out_t1_gate_s15 --dump --gate-manh
echo GATE_SEEDS23_DONE
' > /root/harpll_cot_env/b_gate_seeds23.log 2>&1 < /dev/null &
echo "gate seeds23 queued pid=$!"
