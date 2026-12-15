#!/bin/bash
# E20: 2D+D4 主干 LoRA + 四邻距离回归头联合微调 + Margin(Hydrogen 2026-12-15 裁定 (a))
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[chain] start $(date +%F' '%T)"

echo "[chain] === 0/5 自检(零 GPU) $(date +%T)"
python -m harpll.train_e20_reg --selftest 2>&1 | tail -4
rc0=${PIPESTATUS[0]}
if [ "$rc0" != "0" ]; then echo "[chain] SELFTEST_FAILED rc=$rc0"; exit 3; fi

echo "[chain] === 1/5 训练(6ep, reg head 联合) $(date +%T)"
python -m harpll.train_e20_reg --data data/mix_M50_d4_g2d --out out_e20/R \
    --view nl_grid2d --epochs 6 --ctx 2048 --micro-batch 1 \
    --margin-gamma 2.0 --margin-lambda 0.5 --lam-d 0.2 \
    > out_e20_train.log 2>&1
rc=$?
echo "[chain] train rc=$rc ; $(tail -1 out_e20_train.log | tr '\n' ' ')"
if [ "$rc" != "0" ]; then echo "[chain] TRAIN_ERROR"; exit 4; fi

echo "[chain] === 2/5 冒烟闸门(LM 头 3 题) $(date +%T)"
python _smoke_gate.py --root out_e20/R --view nl_grid2d --data-dir data/e17_eval_orig \
    --limit 3 --device cuda 2>&1 | tee out_calib/e20_smoke.txt
rc2=${PIPESTATUS[0]}
if [ "$rc2" != "0" ]; then echo "[chain] SMOKE_FAILED"; exit 5; fi

echo "[chain] === 3/5 LM 头评测(orig/rot180/rotfliph) $(date +%T)"
ev_lm() { tag=$1; dir=$2
  python -u _e12_rollout.py --root out_e20/R --tag "e20_lm_$tag" --rule none \
      --view nl_grid2d --data-dir "$dir" --device cuda \
      2>&1 | grep --line-buffered -E '^\[e12|Traceback|Error'
}
ev_lm orig     data/e17_eval_orig
ev_lm rot180   data/e17_eval_rot180
ev_lm rotfliph data/e17_eval_rotfliph

echo "[chain] === 4/5 Δ̂ argmin 头评测(orig/rot180/rotfliph) $(date +%T)"
HEAD=out_e20/R/seed20261113/F0/F0_reg_head.pt
ev_reg() { tag=$1; dir=$2
  python -u _e12_rollout.py --root out_e20/R --tag "e20_reg_$tag" --rule none \
      --view nl_grid2d --data-dir "$dir" --device cuda \
      --head "$HEAD" --head-mode reg --head-hidden pre \
      2>&1 | grep --line-buffered -E '^\[e12|Traceback|Error'
}
ev_reg orig     data/e17_eval_orig
ev_reg rot180   data/e17_eval_rot180
ev_reg rotfliph data/e17_eval_rotfliph

echo "[chain] === 5/5 q_f 辅助读数(deep, LM 头) $(date +%T)"
python -u _e11_loop_eval.py --root out_e20/R --tag e20qf --ks 1 --modes qf \
    --bands deep --view nl_grid2d --data-dir data/e17_eval_orig --no-loop \
    2>&1 | tail -4

echo "[chain] ALLDONE $(date +%F' '%T)"
