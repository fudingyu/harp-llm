#!/bin/bash
# D 系链后台轮询器：每 10 分钟一次，DONE/FAIL/TRAIN_FAILED/进程死亡即退出并给 verdict
cd "$(dirname "$0")"
for i in $(seq 1 36); do
  echo "=== POLL $i $(date '+%H:%M') ==="
  OUT=$(python vps_run.py --timeout 120 \
    "cd /root/harpll_cot_env && tail -3 d_chain.log 2>/dev/null; ls D_CHAIN_DONE D_CHAIN_FAIL 2>/dev/null; pgrep -c -f 'd_series_chai[n]|harpll.o1_co[t]|cot_eval_extr[a]|harpll.t1_valu[e]'; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" 2>&1)
  echo "$OUT"
  # 整行匹配（命令回显里含 D_CHAIN_DONE 字样,必须避免自匹配）
  if echo "$OUT" | grep -qE "^D_CHAIN_DONE[[:space:]]*$"; then echo "POLLER_VERDICT: DONE"; exit 0; fi
  if echo "$OUT" | grep -qE "^D_CHAIN_FAIL[[:space:]]*$"; then echo "POLLER_VERDICT: FAIL_MD5"; exit 2; fi
  if echo "$OUT" | grep -q "TRAIN_FAILED"; then echo "POLLER_VERDICT: TRAIN_FAILED"; exit 3; fi
  # 进程计数为 0 且无任何标记 → 链死
  CNT=$(echo "$OUT" | grep -E "^0[[:space:]]*$" | tail -1)
  if [ -n "$CNT" ] && ! echo "$OUT" | grep -qE "^D_CHAIN"; then
    echo "POLLER_VERDICT: PROC_DEAD"; exit 4
  fi
  sleep 600
done
echo "POLLER_VERDICT: TIMEOUT_6H"
