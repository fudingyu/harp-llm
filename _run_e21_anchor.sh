#!/bin/bash
# E21 (路线 B): 2D+D4 逐步自回归四邻距离锚点 + Margin 训练与三朝向零 Oracle 评测
set -euo pipefail
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf

PYTHON="${PYTHON:-python}"
DATA="${DATA:-data/mix_M50_d4_g2d}"
OUT="${OUT:-out_e21/anchor}"
VIEW="${VIEW:-nl_grid2d}"
CTX="${CTX:-3072}"
ANCHOR_MODE="${ANCHOR_MODE:-abs}"
DEVICE="${DEVICE:-cuda}"
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p out_calib "$(dirname "$OUT")"
echo "[e21] start $(date +%F' '%T) mode=${ANCHOR_MODE} ctx=${CTX} device=${DEVICE}"

echo "[e21] === 1/4 零 GPU 自检与长度门禁 $(date +%T)"
"$PYTHON" -m harpll.train_e21_anchor --selftest --anchor-mode "$ANCHOR_MODE"
"$PYTHON" -m harpll.train_e21_anchor --audit-len --data "$DATA" \
    --view "$VIEW" --ctx "$CTX" --anchor-mode "$ANCHOR_MODE" \
    2>&1 | tee out_calib/e21_len_audit.txt

echo "[e21] === 2/4 训练 (6ep, ctx=${CTX}, micro=1, margin=0.5) $(date +%T)"
"$PYTHON" -u -m harpll.train_e21_anchor \
    --data "$DATA" --out "$OUT" --view "$VIEW" \
    --epochs 6 --ctx "$CTX" --micro-batch 1 \
    --anchor-mode "$ANCHOR_MODE" --margin-gamma 2.0 --margin-lambda 0.5 \
    --device "$DEVICE" 2>&1 | tee out_e21_train.log

echo "[e21] === 3/4 3题冒烟闸门 $(date +%T)"
"$PYTHON" -u _e21_anchor_eval.py \
    --root "$OUT" --tag e21_smoke --view "$VIEW" \
    --data-dir data/e17_eval_orig --anchor-mode "$ANCHOR_MODE" \
    --ctx "$CTX" --smoke --limit 3 --device "$DEVICE" \
    2>&1 | tee out_calib/e21_smoke.txt

echo "[e21] === 4/4 三朝向零 Oracle 自回归评测 (orig / rot180 / rotfliph) $(date +%T)"
ev() {
  local tag=$1
  local dir=$2
  local mode=${3:-lm}
  "$PYTHON" -u _e21_anchor_eval.py \
      --root "$OUT" --tag "$tag" --view "$VIEW" \
      --data-dir "$dir" --anchor-mode "$ANCHOR_MODE" \
      --action-mode "$mode" --ctx "$CTX" --device "$DEVICE" \
      2>&1 | tee "out_calib/e21_${tag}.log"
}

ev e21_orig     data/e17_eval_orig     lm
ev e21_rot180   data/e17_eval_rot180   lm
ev e21_rotfliph data/e17_eval_rotfliph lm
# 附带一臂深带 parse 读出对照(零训练,拆清“锚点算对但 LM 没跟从”vs“锚点算错”)
"$PYTHON" -u _e21_anchor_eval.py \
    --root "$OUT" --tag e21_orig_parse --view "$VIEW" \
    --data-dir data/e17_eval_orig --bands deep \
    --anchor-mode "$ANCHOR_MODE" --action-mode parse \
    --ctx "$CTX" --device "$DEVICE" \
    2>&1 | tee out_calib/e21_orig_parse.log

echo "[e21] ALLDONE $(date +%F' '%T)"
