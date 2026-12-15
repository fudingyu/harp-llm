#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
set -x
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 --seed 20261113 \
  --splits ood_len --dir out_t1_beam_s13 --dump --gate-beam
echo BEAM_PILOT_DONE
' > /root/harpll_cot_env/b_beam_pilot.log 2>&1 < /dev/null &
echo "beam pilot queued pid=$!"
