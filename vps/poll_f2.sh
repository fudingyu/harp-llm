#!/bin/bash
# 轮询 VPS 上 F2 的 eval.json,落盘即下载并打印四 split 结果。
# 每 8 分钟查一次,最多 30 轮(4h)。输出到 stdout。
cd "C:/MyData/Development/ZCode/harp-llm/vps" || exit 1
REMOTE=/root/harpll_cot_env/out_v5/seed20261113/F2/eval.json
LOCAL="C:/MyData/Development/ZCode/harp-llm/out/v5_stage1_s13_F2_eval.json"
for i in $(seq 1 30); do
  echo "--- poll $i at $(date +%H:%M:%S) ---"
  OUT=$(python vps_run.py --timeout 90 "test -f $REMOTE && echo RE\"\"ADY || echo NO\"\"TYET" 2>&1 | grep -oE "READY|NOTYET" | head -1)
  echo "status: $OUT"
  if [ "$OUT" = "READY" ]; then
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" python vps_download.py "$REMOTE" "$LOCAL" || exit 2
    echo "=== F2 RESULT ==="
    python -c "
import json
e = json.load(open(r'$LOCAL'))
print('max_new:', e.get('max_new'), 'fmt:', e.get('fmt'))
for sp, d in e['eval'].items():
    print(f\"{sp}: success={d['success']} plan_acc={d.get('plan_acc')} pure_exec={d.get('pure_exec_err')}\")
    for f, v in d['per_family'].items():
        print('   ', f, v)
"
    exit 0
  fi
  sleep 480
done
echo "TIMEOUT: F2 未在 4h 内完成"
exit 3
