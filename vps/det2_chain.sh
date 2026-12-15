#!/bin/bash
# D50 补训(2026-12-04):从 ep3 续训到 6 ep,看 rooms 是否继续涨
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m harpll.o1_cot --data data/mix_D50 --out out_det/D50 \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 \
    --resume-from 3 --probe-every 0 --gen-batch 4 --micro-batch 1 \
    > out_det/D50_train2.log 2>&1
python -m harpll.t3_eval --root out_det/D50 --seed 20261113 \
    --out out_det/D50_t3.json > out_det/D50_eval.log 2>&1
python -m harpll.derail_probe --root out_det/D50 --data data/ood_len3 \
    --split ood_len3 --out out_det/D50_derail.json > out_det/D50_d.log 2>&1
echo "=== DET2 DONE ==="
