#!/bin/bash
# Gemini 交接文档 Step 1:M50r 真基线 + E10 无表对照 + 回归头自由运行(串行,零训练)
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[chain] start $(date +%F' '%T)"

go() { tag=$1; root=$2; shift 2
  if [ -f "out_calib/e12_${tag}_deep.json" ]; then echo "[chain] skip $tag"; return; fi
  echo "[chain] === $tag  root=$root  $*  $(date +%T)"
  python -u _e12_rollout.py --root "$root" --tag "$tag" --rule none --device cuda "$@" 2>&1 \
  | grep --line-buffered -E '^\[e12|Traceback|Error'
}

# 1) M50r 在旋转题面上的真基线(原始无表对照 = e12_m50r_*:32/18/21)
go m50r_rot180   out_m50r/R --data-dir data/rot_r180
go m50r_rotfliph out_m50r/R --data-dir data/rot_fliph
# 2) E10 在无表题面上的严格口径对照(回答:E10 的 0/50 里有多少是"没表"造成的)
go e10_notable   out_e10/R   --data-dir data/probe/notable

# 3) 导出 cls 与 reg 两个头,再各跑一次自由运行
echo "[chain] === e13fix (导出头) $(date +%T)"
python -u _e13_probe.py --root out_m50r/R --train-data data/mix_M50 --per-problem 6 --steps 400 \
  --out out_calib/e13fix_probe.json --device cuda 2>&1 | grep --line-buffered -E '^\[e13|Traceback|Error'
go headcls out_m50r/R --head out_calib/e13fix_head_cls.pt --head-mode cls
go headreg out_m50r/R --head out_calib/e13fix_head_reg.pt --head-mode reg

echo "[chain] ALLDONE $(date +%F' '%T)"
