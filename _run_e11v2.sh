#!/bin/bash
# E11-v2:循环/递归深度(2D 基座;Hydrogen Q5 配方)
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[chain] start $(date +%F' '%T)"

echo "[chain] === 1/3 冒烟(5 步,独立 out 目录) $(date +%T)"
python -m harpll.train_e11_loop --arm A --data data/mix_M50_d4_g2d \
    --out-root out_e11v2_smoke --epochs 1 --loop --g-init 0.25 --gate-lr 5e-3 \
    --freeze-epochs 1 --rounds 2,3 --micro 1 --ctx 2048 --view nl_grid2d \
    --max-steps 5 > out_e11v2_smoke.log 2>&1
rc=$?
echo "[chain] smoke rc=$rc ; $(tail -1 out_e11v2_smoke.log | tr '\n' ' ')"
if [ "$rc" != "0" ]; then echo "[chain] TRAIN_ERROR smoke"; exit 4; fi
if grep -q "NaN" out_e11v2_smoke.log; then echo "[chain] SMOKE_FAILED NaN"; exit 5; fi

echo "[chain] === 2/3 训练(6 轮) $(date +%T)"
python -m harpll.train_e11_loop --arm A --data data/mix_M50_d4_g2d \
    --out-root out_e11v2 --epochs 6 --loop --g-init 0.25 --gate-lr 5e-3 \
    --freeze-epochs 1 --rounds 2,3 --micro 1 --ctx 2048 --view nl_grid2d \
    > out_e11v2_train.log 2>&1
rc=$?
echo "[chain] train rc=$rc ; $(tail -1 out_e11v2_train.log | tr '\n' ' ')"
if [ "$rc" != "0" ]; then echo "[chain] TRAIN_ERROR"; exit 4; fi

echo "[chain] === 3/3 评测(K=1..4) $(date +%T)"
python -u _e11_loop_eval.py --root out_e11v2/A --tag e11v2 --ks 1,2,3,4 \
    --modes qf,free --view nl_grid2d --data-dir data/e17_eval_orig --limit 50 \
    2>&1 | tee out_e11v2_eval.log

echo "[chain] ALLDONE $(date +%F' '%T)"
