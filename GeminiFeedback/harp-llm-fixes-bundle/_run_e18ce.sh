#!/bin/bash
# E18-ce-margin:纯 one-hot CE + 成对 margin(去软目标),再测三套朝向(orig/rot180/rotfliph)
set -euo pipefail
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[chain] start $(date +%F' '%T)"

echo "[chain] === 1/3 训练(纯CE+margin, soft-target=0) $(date +%T)"
python -m harpll.train_e18_soft --data data/mix_M50_d4_g2d --out out_e18/cemargin \
    --view nl_grid2d --epochs 6 --ctx 2048 --micro-batch 1 \
    --soft-target 0 --margin-gamma 2.0 --margin-lambda 0.5 \
    > out_e18_cemargin.log 2>&1
rc=$?
echo "[chain] train rc=$rc ; $(tail -1 out_e18_cemargin.log | tr '\n' ' ')"
if [ "$rc" != "0" ]; then echo "[chain] TRAIN_ERROR"; exit 4; fi

echo "[chain] === 2/3 冒烟闸门 $(date +%T)"
python _smoke_gate.py --root out_e18/cemargin --view nl_grid2d \
    --data-dir data/e17_eval_orig --limit 3 --device cuda \
    2>&1 | tee out_calib/e18_cemargin_smoke.txt
rc2=${PIPESTATUS[0]}
if [ "$rc2" != "0" ]; then echo "[chain] SMOKE_FAILED"; exit 5; fi

echo "[chain] === 3/3 评测(orig + rot180 + rotfliph) $(date +%T)"
ev() { tag=$1; dir=$2
  mkdir -p out_calib
  python -u _e12_rollout.py --root out_e18/cemargin --tag "$tag" --rule none \
      --view nl_grid2d --data-dir "$dir" --device cuda \
      2>&1 | tee "out_calib/e12_${tag}.log"
}
ev e18cemargin       data/e17_eval_orig
ev e18cemargin_rot180  data/e17_eval_rot180
ev e18cemargin_rotfliph data/e17_eval_rotfliph

echo "[chain] ALLDONE $(date +%F' '%T)"
