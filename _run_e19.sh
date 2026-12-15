#!/bin/bash
# E19:Qwen3-0.6B 纯全注意力底座基线(Hydrogen Q6;同 E17 配方 2D+D4)
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3-0.6B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[chain] start $(date +%F' '%T)"

echo "[chain] === 1/4 上卡前检查 $(date +%T)"
python _e19_check.py data/mix_M50_d4_g2d /root/harpll_cot_env/model/Qwen3-0.6B-hf 2048 2>&1 | tee out_calib/e19_check.txt
rc=${PIPESTATUS[0]}
if [ "$rc" != "0" ]; then echo "[chain] CHECK_FAILED rc=$rc"; exit 4; fi

echo "[chain] === 2/4 训练(Qwen3-0.6B,同 E17 配方) $(date +%T)"
python -m harpll.o1_cot --data data/mix_M50_d4_g2d --out out_e19/R \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 --view nl_grid2d \
    --probe-every 0 --gen-batch 4 --micro-batch 1 > out_e19_train.log 2>&1
rc=$?
echo "[chain] 训练退出码 $rc ; $(tail -1 out_e19_train.log | tr '\n' ' ')"
if [ "$rc" != "0" ]; then echo "[chain] TRAIN_ERROR"; exit 4; fi

echo "[chain] === 3/4 冒烟闸门(3 题) $(date +%T)"
python _smoke_gate.py --root out_e19/R --view nl_grid2d --data-dir data/e17_eval_orig \
    --limit 3 --device cuda 2>&1 | tee out_calib/e19_smoke.txt
rc2=${PIPESTATUS[0]}
if [ "$rc2" != "0" ]; then echo "[chain] SMOKE_FAILED rc=$rc2"; exit 5; fi

echo "[chain] === 4/4 评测(三带) $(date +%T)"
python -u _e12_rollout.py --root out_e19/R --tag e19_orig --rule none \
    --view nl_grid2d --data-dir data/e17_eval_orig --device cuda \
    2>&1 | grep --line-buffered -E '^\[e12|Traceback|Error'

echo "[chain] ALLDONE $(date +%F' '%T)"
