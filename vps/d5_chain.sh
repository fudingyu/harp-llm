#!/bin/bash
# 实验 5 + 6:绕行机制的诊断(零训练,~35 min)
# 预注册:docs/PREREG-DIAG-2026-12-03.md §1/§2
# 目的:判定绕行弱点在"能力层"还是"数据层",决定实验 4/7 的优先级
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HARP_LORA_R=16
mkdir -p out_d5

# ---------- smoke:确认 ckpt 可加载 + 一题能跑通(防 35 min 后才发现路径错) ----------
python -m harpll.d_prime_strat --root out_k/best --seed 20261113 \
  --data data/ood_len3 --split ood_len3 --k 2 --limit 2 \
  --out out_d5/smoke.json > out_d5/smoke.log 2>&1
if ! grep -q "saved" out_d5/smoke.log; then
  echo SMOKE_FAIL; cat out_d5/smoke.log; exit 2
fi
touch out_d5/SMOKE_OK

# ---------- 实验 5:D′ 按绕行步分层 ----------
python -m harpll.d_prime_strat --root out_k/best --seed 20261113 \
  --data data/ood_len3 --split ood_len3 --k 8 \
  --out out_d5/detour_strat.json > out_d5/exp5.log 2>&1
touch out_d5/EXP5_DONE
echo "=== 实验 5 读数 ==="
grep -E "q_detour|verdict|n_pairs" out_d5/exp5.log

# ---------- 实验 6a:深带 pass@k 采样 ----------
python -m harpll.passk --data data/ood_len3 --ckpt-name out_k/best \
  --seed 20261113 --k 64 --pools ood_len --lora-rank 16 \
  --out out_d5/passk_oodlen3.json > out_d5/exp6_sample.log 2>&1
touch out_d5/EXP6_SAMPLE_DONE

# ---------- 实验 6b:按绕行步数分组 ----------
python -m harpll.passk_strat --passk out_d5/passk_oodlen3.json \
  --pool ood_len --data data/ood_len3 --split ood_len3 \
  --out out_d5/passk_strat.json > out_d5/exp6_strat.log 2>&1
touch out_d5/EXP6_DONE
echo "=== 实验 6 读数 ==="
cat out_d5/exp6_strat.log

# ---------- 联合判定 ----------
python - <<'PY'
import json
try:
    d5 = json.load(open("out_d5/detour_strat.json"))
    d6 = json.load(open("out_d5/passk_strat.json"))
except Exception as e:
    print("READ_FAIL", e); raise SystemExit(0)

print("\n===== 联合判定 =====")
print("实验 5: q_detour=%.4f q_normal=%.4f delta=%+.4f ⇒ %s"
      % (d5["q_detour"], d5["q_normal"], d5["delta"], d5["verdict"]))
g = d6["groups"].get("det2plus", {})
c = g.get("pass_at_k", {})
p64 = c.get("64", c.get("32", None))
print("实验 6: det>=2 组 n=%s pass@64=%s" % (g.get("n_problems"), p64))

v5 = d5["verdict"]
if p64 is None:
    v6 = "UNKNOWN"
elif p64 >= 0.5:
    v6 = "DECODE_SIDE"
elif p64 <= 0.2:
    v6 = "CAPABILITY"
else:
    v6 = "AMBIGUOUS"
print("实验 6 判定: %s" % v6)

if v5 == "DATA_COVERAGE" and v6 in ("DECODE_SIDE", "AMBIGUOUS"):
    print("=> 推荐: 实验 4(加数据)为主攻")
elif v5 == "CAPABILITY" and v6 == "DECODE_SIDE":
    print("=> 推荐: 实验 7(加权) + 解码侧重排;实验 4 降级")
else:
    print("=> 推荐: 实验 7(加权) 优先;实验 4 暂缓")
print("(按预注册 §6.2:冲突时以实验 6 为准)")
PY
echo D5_GATE_DONE
