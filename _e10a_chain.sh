#!/bin/bash
# 实验 10a 顺序执行链 —— 在 VPS 上跑(遵循 vps/README.md 的三件套口径)
# 启动:
#   env -C /root/harpll_cot_env bash _e10a_chain.sh > e10a_chain.log 2>&1 < /dev/null &
# 监视: grep -E '^\[chain\]' e10a_chain.log
set -u
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf

VARIANTS="true notable shuffled plus7 amp9 amp99 amp99S rowshift1 colshift1 rot180 const0 amp99L"

echo "[chain] start $(date +%F' '%T)"
for v in $VARIANTS; do
  if [ -f "out_calib/probe_$v.json" ]; then
    echo "[chain] skip $v (已存在)"
    continue
  fi
  echo "[chain] === probe $v $(date +%T)"
  python -u _e10_probe_run.py --data "data/probe/$v" --tag "$v" --device cuda 2>&1 \
    | grep -E '\[probe:|Traceback|Error|error'
  echo "[chain] === probe $v done $(date +%T)"
done

# 四变体自由运行(护栏 + notable 辅助读数)
for v in true notable shuffled amp99; do
  for b in in mid deep; do
    if [ -f "out_calib/s12_e10a_${v}_${b}.json" ]; then
      echo "[chain] skip free $v $b (已存在)"
      continue
    fi
    echo "[chain] === free $v $b $(date +%T)"
    python -u _s12_discriminator.py --band "$b" --root out_e10/R \
      --data-dir "data/probe/$v" --device cuda --tag "e10a_${v}_${b}" --max-steps 0 2>&1 \
      | grep -E '\[s12:|Traceback|Error|error'
    echo "[chain] === free $v $b done $(date +%T)"
  done
done

echo "[chain] ALLDONE $(date +%F' '%T)"
