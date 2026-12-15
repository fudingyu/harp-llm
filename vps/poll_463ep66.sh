#!/bin/bash
# 轮询 F0@463×66ep(数据 vs 步数隔离臂)的 eval.json,落盘即下载并打印曲线+四 split。
cd "C:/MyData/Development/ZCode/harp-llm/vps" || exit 1
REMOTE=/root/harpll_cot_env/out_v5_f0_463ep66/seed20261113/F0/eval.json
TLOG=/root/harpll_cot_env/out_v5_f0_463ep66/seed20261113/F0/train_log.json
LOCAL="C:/MyData/Development/ZCode/harp-llm/out/v5_f0_463ep66_s13_eval.json"
LOCAL_TL="C:/MyData/Development/ZCode/harp-llm/out/v5_f0_463ep66_s13_train_log.json"
for i in $(seq 1 40); do
  echo "--- poll $i at $(date +%H:%M:%S) ---"
  OUT=$(python vps_run.py --timeout 90 "test -f $REMOTE && echo RE\"\"ADY || echo NO\"\"TYET" 2>&1 | grep -oE "READY|NOTYET" | head -1)
  echo "status: $OUT"
  if [ "$OUT" = "READY" ]; then
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" python vps_download.py "$REMOTE" "$LOCAL" || exit 2
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" python vps_download.py "$TLOG" "$LOCAL_TL" || exit 2
    echo "=== 463x66ep CURVE ==="
    python -c "
import json
d = json.load(open(r'$LOCAL_TL', encoding='utf-8'))
for e in d:
    p = e.get('probe') or {}
    print(f\"  ep{e['ep']:3d} loss={e.get('loss_tail')} \" + ' '.join(f'{k}={v:.3f}' for k, v in p.items()))
"
    echo "=== 463x66ep RESULT ==="
    python -c "
import json
e = json.load(open(r'$LOCAL', encoding='utf-8'))
for sp, d in e['eval'].items():
    print(f\"{sp}: success={d['success']}\")
    for f, v in d['per_family'].items():
        print('   ', f, v)
"
    exit 0
  fi
  sleep 480
done
echo "TIMEOUT: 463x66ep 未在 5.3h 内完成"
exit 3
