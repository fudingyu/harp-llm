#!/bin/bash
# E23: 0.8B 全参微调(对照 E18-ce-margin 的 LoRA 基线) + 三朝向评测
set -euo pipefail
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
PYTHON="${PYTHON:-python}"
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

OUT="${OUT:-out_e23/R}"
CTX="${CTX:-2048}"
mkdir -p out_calib "$OUT"
echo "[e23] start $(date +%F' '%T) out=${OUT} ctx=${CTX}"

echo "[e23] === 0/3 零 GPU 自检 $(date +%T)"
"$PYTHON" -m harpll.train_e23_fft --selftest

echo "[e23] === 1/3 上机前测速(10 步,记显存峰值与步时) $(date +%T)"
"$PYTHON" -u -m harpll.train_e23_fft --max-steps 10 --out out_e23/probe --ctx "$CTX" \
    2>&1 | tee out_e23_probe.log

echo "[e23] === 2/3 全参训练(6 个 epoch) $(date +%T)"
"$PYTHON" -u -m harpll.train_e23_fft --out "$OUT" --ctx "$CTX" \
    > out_e23_train.log 2>&1
rc=$?
echo "[e23] train rc=$rc ; $(tail -1 out_e23_train.log | tr '\n' ' ')"
if [ "$rc" != "0" ]; then echo "[e23] TRAIN_ERROR"; exit 4; fi

echo "[e23] === 3/3 三朝向评测(精确最优长度,动作读出位置与训练对齐) $(date +%T)"
ev() {
  local tag=$1
  local dir=$2
  "$PYTHON" -u _e12_rollout.py --root "$OUT" --tag "$tag" --rule none \
      --view nl_grid2d --data-dir "$dir" --device cuda \
      --full-ckpt --lm-hidden pre 2>&1 | tee "out_calib/e12_${tag}.log"
}
ev e23_fft_orig     data/e17_eval_orig
ev e23_fft_rot180   data/e17_eval_rot180
ev e23_fft_rotfliph data/e17_eval_rotfliph

echo "[e23] ALLDONE $(date +%F' '%T)"
