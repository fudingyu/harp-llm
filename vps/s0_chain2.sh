#!/bin/bash
# Stage 0 续跑:s13 T=0.85/0.7(不跑 greedy)+ s14/s15 T=1.0
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=s0_chain2.log
mark(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
mark "S0b start"
python -m harpll.s0_diag --seed 20261113 --temps 0.85,0.7 \
  --k 64 --max-new 640 --out out_s0/s0_s13.json > s0_s13b.log 2>&1
mark "s13b rc=$?"
python -m harpll.s0_diag --seed 20261114 --temps 1.0 \
  --k 64 --max-new 640 --out out_s0/s0_s14.json > s0_s14.log 2>&1
mark "s14 rc=$?"
python -m harpll.s0_diag --seed 20261115 --temps 1.0 \
  --k 64 --max-new 640 --out out_s0/s0_s15.json > s0_s15.log 2>&1
mark "s15 rc=$?"
echo "S0_DONE $(date '+%F %T')" > S0_DONE
mark "S0_DONE"
