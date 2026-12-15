#!/bin/bash
# S13-DT 训练后评估:两臂 × (深带 / 带内护栏 / 中带) + 深陷阱探针
# 用法(在 /root/harpll_cot_env 下): bash _s13_eval.sh T   (或 C)
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ARM=$1
[ -z "$ARM" ] && { echo "need arm T or C"; exit 1; }
ROOT=out_dt/$ARM
OUT=out_dt
mkdir -p $OUT

echo "=== [$ARM] 深带 free/free_nv ==="
python -u _s12_discriminator.py --band deep --root $ROOT --device cuda \
    --tag dt${ARM}_deep --max-steps 0 > $OUT/eval_${ARM}_deep.log 2>&1 || true

echo "=== [$ARM] 带内护栏 ==="
python -u _s12_discriminator.py --band in --root $ROOT --device cuda \
    --tag dt${ARM}_in --max-steps 0 > $OUT/eval_${ARM}_in.log 2>&1 || true

echo "=== [$ARM] 中带 ==="
python -u _s12_discriminator.py --band mid --root $ROOT --device cuda \
    --tag dt${ARM}_mid --max-steps 0 > $OUT/eval_${ARM}_mid.log 2>&1 || true

echo "=== [$ARM] 深陷阱 teacher-forced 探针 ==="
python -u _dt_probe.py --root $ROOT --tag dt${ARM} > $OUT/probe_${ARM}.log 2>&1 || true

echo "=== [$ARM] DONE ==="
tail -1 $OUT/eval_${ARM}_deep.log
tail -4 $OUT/probe_${ARM}.log
