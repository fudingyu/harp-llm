#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
nohup bash -c '
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 --seed 20261114 \
  --splits iid_val,iid_test,ood_comp,ood_len --dir out_t1_value_s14 --dump
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 --seed 20261115 \
  --splits iid_val,iid_test,ood_comp,ood_len --dir out_t1_value_s15 --dump
echo FILTER_SEEDS2_DONE
' > /root/harpll_cot_env/b_filter_seeds2.log 2>&1 < /dev/null &
echo "filter seeds2 queued pid=$!"
