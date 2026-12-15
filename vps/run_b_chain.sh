#!/bin/bash
# B 线串行链:等 A3 完成后跑 TF 探针 + 价值头抽取/训练 + 搜索。
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
# 等训练与 A3 都退出
while pgrep -f 'harpll.o1_cot' > /dev/null || pgrep -f 'harpll.cot_eval_extra' > /dev/null; do sleep 20; done
nohup bash -c '
set -x
python -m harpll.t1_tf_probe --root out_v5 --data data/pilot_v5 --cond F0 \
  --seeds 20261113 --splits ood_comp,ood_len,iid_test --out out_tf_probe
python -m harpll.t1_value extract --root out_v5 --data data/pilot_v5 \
  --seed 20261113 --splits train,iid_val,ood_comp,ood_len --n-train 400 --n-walk 2 --batch 16 \
  --dir out_t1_value
python -m harpll.t1_value train --dir out_t1_value --data data/pilot_v5 \
  --eval-splits iid_val,ood_comp,ood_len
python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 \
  --seed 20261113 --splits ood_comp,ood_len --dir out_t1_value --dump
python -m harpll.t1_value search --root out_v5 --data data/pilot_v5 \
  --seed 20261113 --splits ood_comp,ood_len --dir out_t1_value --dump
echo B_CHAIN_DONE
' > /root/harpll_cot_env/b_chain.log 2>&1 < /dev/null &
echo "B queued pid=$!"
