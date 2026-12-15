#!/bin/bash
# T3 链(2026-11-28):P0 插值扫描 -> A GRPO+PBRS pilot(预注册 §13)
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
mkdir -p out_t3

python -m harpll.t2l_interp --seed 20261113 --pref out_t2_pref \
  --alphas 1.0,0.7,0.5,0.3 --out out_t3/p0_interp.json \
  > out_t3/p0.log 2>&1
echo $? > out_t3/P0_RC
touch out_t3/P0_DONE

python -m harpll.train_t3_grpo --seed 20261113 --data data/t2long \
  --out-root out_t3 --updates 600 --eval-every 100 --max-hours 3.5 \
  > out_t3/a_train.log 2>&1
echo $? > out_t3/A_RC
touch out_t3/A_DONE
