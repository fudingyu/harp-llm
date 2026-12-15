#!/bin/bash
# S0-a:三带 + v8 同口径 derail 探针(2026-12-03 晚)
#
# 目的:拿"带内(15-30)留出题上的冲突步错误率"—— 这个数决定 S4 生死。
#   带内 ≈2-3%  => 深带错误率是带内的 3-4 倍 => 带特异因素 => S4 复活
#   带内 ≈8-10% => 分布内就没掌握 => S4 关闭
#
# 同时补 v8 的同口径 q_f(一直欠着,是判断 S1 插值复评是否必要的前提)。
#
# 产物:out_s0a/*.json,每个含 summary.onpath(正确口径 + 冲突步四分类)
set -e
cd /root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
mkdir -p out_s0a

run() {   # run <root> <tag> <data> <split>
  local root="$1" tag="$2" data="$3" split="$4"
  local out="out_s0a/${tag}_${split}.json"
  if [ -f "$out" ]; then echo "[skip] $out exists"; return; fi
  echo "=== $tag / $split ($data) ==="
  python -m harpll.derail_probe --root "$root" --seed 20261113 \
      --data "$data" --split "$split" --out "$out"
}

# BEST:三带
run out_k/best best data/pilot_v8   ood_len
run out_k/best best data/ood_len2   ood_len2
run out_k/best best data/ood_len3   ood_len3

# v8:三带(同口径基线,一直欠着)
run out_v8     v8   data/pilot_v8   ood_len
run out_v8     v8   data/ood_len2   ood_len2
run out_v8     v8   data/ood_len3   ood_len3

echo "=== S0-a DONE ==="
python - <<'PY'
import json, glob, os
print("%-22s %6s %6s %8s %8s %8s" % ("file","succ","nconf","conf_acc","non_acc","pkeep_med"))
for f in sorted(glob.glob("out_s0a/*.json")):
    d = json.load(open(f, encoding="utf-8"))
    o = d["summary"].get("onpath", {})
    ca = o.get("onpath_forced_conflict_any", {})
    na = o.get("onpath_forced_nonconflict", {})
    pk = o.get("p_keep_conflict_err") or {}
    print("%-22s %6.2f %6d %8s %8s %8s" % (
        os.path.basename(f), d["summary"]["success"], ca.get("n", 0),
        ca.get("acc"), na.get("acc"), pk.get("median")))
PY
