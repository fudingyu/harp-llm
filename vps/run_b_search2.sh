#!/bin/bash
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
while pgrep -f 'harpll.o1_cot' > /dev/null; do sleep 20; done
nohup bash -c '
python -m harpll.t1_value search --root out_v5 --data data/pilot_v5 \
  --seed 20261113 --splits iid_val,iid_test,ood_comp,ood_len --dir out_t1_value --dump
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 \
  --seed 20261113 --splits iid_val,iid_test,ood_comp,ood_len --dir out_t1_value --dump
echo B_SEARCH2_DONE
' > /root/harpll_cot_env/b_search2.log 2>&1 < /dev/null &
echo "search2 queued pid=$!"
