#!/bin/bash
# Stage 1 (S1-REC): ~10.6M 纯全注意力双向递归 K∈{1,2,4,8} 扫描与三朝向评测
set -euo pipefail

cd "${REPO_DIR:-/root/harpll_cot_env}"
# 与已跑通的 _run_e21_anchor.sh 对齐：VPS 上默认 python3 可能指向系统环境（无 torch），
# 须用 conda 的 python 并补 PYTHONPATH。
PYTHON="${PYTHON:-python}"
DATA="${DATA:-data/mix_M50_d4_g2d}"
OUT_ROOT="${OUT_ROOT:-out_s1_rec}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p out_calib "$OUT_ROOT"
echo "[s1_rec] start $(date +%F' '%T) data=${DATA} epochs=${EPOCHS} bs=${BATCH_SIZE} device=${DEVICE}"

echo "[s1_rec] === 0/5 零 GPU 不变量自检 $(date +%T)"
# --data "$DATA"：保证以后换目录扫数据剂量时，也先过 <=24x24 画布上限检查
"$PYTHON" -m harpll.stage1_grid --selftest --data "$DATA"
"$PYTHON" -m harpll.stage1_rec_model --selftest
"$PYTHON" -m harpll.train_stage1_rec --selftest

echo "[s1_rec] === 1/5 K=1 基线训练与 L0 门禁 $(date +%T)"
"$PYTHON" -u -m harpll.train_stage1_rec \
    --k-loops 1 --data "$DATA" --out "${OUT_ROOT}/k1" --eval-out out_calib \
    --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --device "$DEVICE" \
    --enforce-l0-gate 2>&1 | tee "${OUT_ROOT}/k1.log"

for K in 2 4 8; do
  echo "[s1_rec] === K=${K} 训练与三朝向评测 $(date +%T)"
  "$PYTHON" -u -m harpll.train_stage1_rec \
      --k-loops "$K" --data "$DATA" --out "${OUT_ROOT}/k${K}" --eval-out out_calib \
      --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --device "$DEVICE" \
      2>&1 | tee "${OUT_ROOT}/k${K}.log"
done

echo "[s1_rec] === 5/5 汇总对比表 $(date +%T)"
"$PYTHON" - <<'PY' 2>&1 | tee out_calib/s1rec_table.txt
import json, os

lines = ["K | val_opt | orig (in/mid/deep) | deep_non_gate | rot180_deep | rotfliph_deep | deep_bait9+"]
lines.append("---|---:|---:|---:|---:|---:|---:")
for k in (1, 2, 4, 8):
    fp = f"out_calib/s1rec_k{k}_summary.json"
    if not os.path.exists(fp):
        lines.append(f"K={k} | MISSING")
        continue
    d = json.load(open(fp, encoding="utf-8"))
    r = d["results"]
    def fmt_ori(o):
        od = r.get(o, {})
        return "/".join(str(od.get(b, {}).get("ok", "-")) for b in ("in", "mid", "deep"))
    od = r.get("orig", {}).get("deep", {})
    b9 = od.get("bait_by_depth", {}).get("9+", {})
    b9s = f"{b9.get('ok', 0)}/{b9.get('n', 0)}" if b9 else "-"
    lines.append(
        f"K={k} | {d.get('best_val_opt', '-')} | {fmt_ori('orig')} | "
        f"{od.get('non_gate_ok', '-')}/{od.get('non_gate_total', '-')} | "
        f"{r.get('rot180', {}).get('deep', {}).get('ok', '-')} | "
        f"{r.get('rotfliph', {}).get('deep', {}).get('ok', '-')} | {b9s}"
    )
print("\n".join(lines))
PY

echo "[s1_rec] ALLDONE $(date +%F' '%T)"
