#!/bin/bash
# E 系链 poller: 文件存在性判定(链写的内容不是标记串,grep 内容必失配),
# 100×10min ≈ 16.7h
cd /root/harpll_cot_env
for i in $(seq 1 100); do
  if [ -f E_CHAIN_FAIL ]; then
    echo "E_VERDICT=FAIL: $(cat E_CHAIN_FAIL)"
    tail -20 e_chain.log
    exit 2
  fi
  if [ -f E_CHAIN_DONE ]; then
    echo "E_VERDICT=DONE: $(cat E_CHAIN_DONE)"
    grep -E "GATE|rc=|BACKUP|VERDICT" e_chain.log | tail -30
    exit 0
  fi
  if ! pgrep -f "e_chain.sh|harpll\.(passk|grpo_e1|e2_sft|cot_eval_extra|t1_value)" >/dev/null 2>&1; then
    sleep 60
    if [ ! -f E_CHAIN_DONE ] && [ ! -f E_CHAIN_FAIL ]; then
      echo "E_VERDICT=PROC_DEAD(链进程消失且无标记)"
      tail -30 e_chain.log
      exit 3
    fi
  fi
  sleep 600
done
echo "E_VERDICT=TIMEOUT_16H"
tail -30 e_chain.log
exit 4
