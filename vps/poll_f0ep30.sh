#!/bin/bash
# 轮询 VPS 上 F0@30ep 的 eval.json,落盘即下载,并打印 grokking 曲线 + 四 split 结果。
# 每 8 分钟查一次,最多 45 轮(6h)。输出到 stdout。
cd "C:/MyData/Development/ZCode/harp-llm/vps" || exit 1
REMOTE=/root/harpll_cot_env/out_v5_f0ep30/seed20261113/F0/eval.json
TLOG=/root/harpll_cot_env/out_v5_f0ep30/seed20261113/F0/train_log.json
LOCAL="C:/MyData/Development/ZCode/harp-llm/out/v5_f0ep30_s13_eval.json"
LOCAL_TL="C:/MyData/Development/ZCode/harp-llm/out/v5_f0ep30_s13_train_log.json"
for i in $(seq 1 45); do
  echo "--- poll $i at $(date +%H:%M:%S) ---"
  OUT=$(python vps_run.py --timeout 90 "test -f $REMOTE && echo RE\"\"ADY || echo NO\"\"TYET" 2>&1 | grep -oE "READY|NOTYET" | head -1)
  echo "status: $OUT"
  if [ "$OUT" = "READY" ]; then
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" python vps_download.py "$REMOTE" "$LOCAL" || exit 2
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" python vps_download.py "$TLOG" "$LOCAL_TL" || exit 2
    echo "=== F0@30ep GROKKING CURVE ==="
    python -c "
import json
d = json.load(open(r'$LOCAL_TL', encoding='utf-8'))
for e in d:
    p = e.get('probe') or {}
    print(f\"  ep{e['ep']:2d} loss={e.get('loss_tail')} \" + ' '.join(f'{k}={v:.3f}' for k, v in p.items()))
"
    echo "=== F0@30ep RESULT ==="
    python -c "
import json
e = json.load(open(r'$LOCAL', encoding='utf-8'))
print('max_new:', e.get('max_new'), 'fmt:', e.get('fmt'))
for sp, d in e['eval'].items():
    print(f\"{sp}: success={d['success']}\")
    for f, v in d['per_family'].items():
        print('   ', f, v)
"
    exit 0
  fi
  sleep 480
done
echo "TIMEOUT: F0@30ep 未在 6h 内完成"
exit 3
