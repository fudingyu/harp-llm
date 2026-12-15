#!/bin/bash
# E16 方向增广训练:远端生成增广数据 → 三项检查 → 训练 → 三套评测(串行)
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[chain] start $(date +%F' '%T)"

if [ ! -f data/mix_M50_d4/samples.jsonl ]; then
  echo "[chain] === 1/4 生成增广数据 $(date +%T)"
  python -m harpll.gen_d4_aug --src data/mix_M50 --out data/mix_M50_d4 --per 1 2>&1 | tail -3
fi

echo "[chain] === 2/4 上卡前检查 $(date +%T)"
python _e16_check.py data/mix_M50_d4 data/mix_M50 2>&1 | tee out_calib/e16_check.txt
rc=${PIPESTATUS[0]}
if [ "$rc" != "0" ]; then echo "[chain] CHECK_FAILED rc=$rc"; exit 4; fi

echo "[chain] === 3/4 训练 $(date +%T)"
python -m harpll.o1_cot --data data/mix_M50_d4 --out out_e16/R \
    --conditions F0 --seeds 20261113 --epochs 6 --ctx 2048 \
    --probe-every 0 --gen-batch 4 --micro-batch 1 > out_e16_train.log 2>&1
echo "[chain] 训练退出码 $? ; $(tail -2 out_e16_train.log | tr '\n' ' ')"

echo "[chain] === 4/4 评测 $(date +%T)"
ev() { tag=$1; dir=$2
  python -u _e12_rollout.py --root out_e16/R --tag "e16_$tag" --rule none --data-dir "$dir" --device cuda 2>&1 \
  | grep --line-buffered -E '^\[e12|Traceback|Error'
}
ev orig     ""          # 空=用脚本自带的三带(与 M50r 基线同口径)
ev rot180   data/rot_r180
ev rotfliph data/rot_fliph

echo "[chain] ALLDONE $(date +%F' '%T)"
