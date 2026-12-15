#!/bin/bash
# 实验 4:绕行步定向增广(预注册 docs/PREREG-DETOUR-2026-12-03.md)
# 依据:docs/DETOUR-HOTSPOT-2026-12-03.md(绕行步 hazard 25% vs 2.68%, p=1.9e-06)
# 数据:data/pilot_v8d(本地已生成并过审计,md5 fe3b42097748486021972b396d4e56a9)
# 判据:深带 success >=0.40 且 绕行 hazard <=15%;护栏 带内 >=0.57
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HARP_LORA_R=16
mkdir -p out_dt

# 前置:数据完整性(与本地 md5 对照,防止上传截断)
python - <<'PY'
import hashlib, json, sys
p = "data/pilot_v8d/samples.jsonl"
m = hashlib.md5(open(p, "rb").read()).hexdigest()
print("v8d md5 =", m)
if m != "fe3b42097748486021972b396d4e56a9":
    print("V8D_MD5_MISMATCH"); sys.exit(3)
recs = [json.loads(l) for l in open(p, encoding="utf-8")]
print("rows =", len(recs))
assert len(recs) == 3959, len(recs)
PY
[ $? -ne 0 ] && { echo V8D_DATA_BAD; exit 2; }
touch out_dt/DATA_OK

# ---------- 训练:12 ep(与 BEST 同 seed,唯一变量=数据) ----------
python -m harpll.train_b_sft --data data/pilot_v8d --replay-data data/pilot_v8d \
  --init-root none --out-root out_dt/dt1 \
  --seed 20261113 --epochs 12 --lr 1e-4 --mix 0 \
  > out_dt/dt1_train.log 2>&1 || { echo DT1_TRAIN_FAIL; exit 1; }
touch out_dt/DT1_TRAIN_DONE

# ---------- 三带评测 ----------
python -m harpll.t3_eval --root out_dt/dt1 --seed 20261113 \
  --out out_dt/dt1_t3.json > out_dt/dt1_eval.log 2>&1
touch out_dt/DT1_EVAL_DONE

# ---------- 深带脱轨探针(读 forced 正确率 + 绕行 hazard) ----------
python -m harpll.derail_probe --root out_dt/dt1 --seed 20261113 \
  --data data/ood_len3 --split ood_len3 \
  --out out_dt/dt1_derail.json > out_dt/dt1_derail.log 2>&1
touch out_dt/DT1_DERAIL_DONE

# ---------- 绕行分层归因(清洁口径) ----------
python -m harpll.geo_attrib out_dt/dt1_derail.json data/ood_len3/samples.jsonl \
  > out_dt/dt1_attrib.log 2>&1
touch out_dt/DT1_ATTRIB_DONE

echo DT_ALL_DONE

# ---------- 门禁:主判据 ----------
python - <<'PY'
import json, sys
t3 = json.load(open("out_dt/dt1_t3.json"))
by = {r["split"]: r for r in t3["rows"]}
deep = by["ood_len3"]["success"]
inb = by["ood_len"]["success"]
mid = by["ood_len2"]["success"]
d = json.load(open("out_dt/dt1_derail.json"))["summary"]
forced = d["step_acc_forced"]
print("== 判据读数 ==")
print("  深带 success   = %.2f  (主判据 >=0.40, 基线 0.32)" % deep)
print("  forced 正确率  = %.4f (主判据 >=0.78, 基线 0.7152)" % forced)
print("  带内 success   = %.2f  (护栏 >=0.57, 基线 0.60)" % inb)
print("  中带 success   = %.2f  (护栏 >=0.44, 基线 0.44)" % mid)
ok_main = deep >= 0.40
ok_forced = forced >= 0.78
ok_guard = inb >= 0.57
if ok_main and ok_forced:
    print("VERDICT=PASS")
elif ok_main or ok_forced:
    print("VERDICT=PARTIAL")
else:
    print("VERDICT=FAIL")
print("GUARD_INBAND=%s" % ("OK" if ok_guard else "REGRESSED"))
PY
echo DT_GATE_DONE
