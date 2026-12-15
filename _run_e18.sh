#!/bin/bash
# E18:损失改造(并列最优软目标 / 软目标+成对 hinge),对照=E17(同数据同视角纯 CE)
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "[chain] start $(date +%F' '%T)"

run_arm() { name=$1; lam=$2; tag=$3
  echo "[chain] === $name 训练(lam=$lam) $(date +%T)"
  python -m harpll.train_e18_soft --data data/mix_M50_d4_g2d --out "out_e18/$name" \
      --view nl_grid2d --epochs 6 --ctx 2048 --micro-batch 1 \
      --margin-gamma 2.0 --margin-lambda "$lam" > "out_e18_${name}.log" 2>&1
  rc=$?
  echo "[chain] $name 训练退出码 $rc ; $(tail -1 out_e18_${name}.log | tr '\n' ' ')"
  if [ "$rc" != "0" ]; then echo "[chain] TRAIN_ERROR $name"; exit 4; fi
  echo "[chain] === $name 冒烟闸门 $(date +%T)"
  python _smoke_gate.py --root "out_e18/$name" --view nl_grid2d \
      --data-dir data/e17_eval_orig --limit 3 --device cuda \
      2>&1 | tee "out_calib/e18_${name}_smoke.txt"
  rc2=${PIPESTATUS[0]}
  if [ "$rc2" != "0" ]; then echo "[chain] SMOKE_FAILED $name"; exit 5; fi
  echo "[chain] === $name 评测 $(date +%T)"
  python -u _e12_rollout.py --root "out_e18/$name" --tag "$tag" --rule none \
      --view nl_grid2d --data-dir data/e17_eval_orig --device cuda \
      2>&1 | grep --line-buffered -E '^\[e12|Traceback|Error'
}

run_arm soft   0     e18soft
run_arm margin 0.5   e18margin

echo "[chain] ALLDONE $(date +%F' '%T)"
