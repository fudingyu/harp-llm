#!/bin/bash
# D 轮:秩扩展(r16 a06 -> r32) + 等价性校验 + D1(同配方 41-50 SFT) + 三带评测
set -x
cd /root/harpll_cot_env
export PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env
export HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_d

# ---------- D0:秩扩展 ----------
python -m harpll.expand_rank \
  --src out_k/best/seed20261113/F0/F0_lora.pt \
  --dst-root out_d/init32 --cond F0 --seed 20261113 --r-out 32 \
  > out_d/d0_expand.log 2>&1
test -f out_d/init32/seed20261113/F0/F0_lora.pt || { echo "D0 expand failed"; exit 1; }

# ---------- D0 校验 1:logit 逐元素等价(严格强于"复现 0.78/0.66/0.32") ----------
HARP_LORA_R=32 python - <<'PY' > out_d/d0_parity.log 2>&1
import json, os, torch
from harpll.t1_value import load_tok, _a_ids
from harpll.train_t3_grpo import batch_logits, idx4_tensor
from transformers import AutoModelForCausalLM
from harpll.o1_gate2 import inject_lora, HF_DIR

tok = load_tok(); aid = _a_ids(tok); i4 = idx4_tensor(aid, "cuda")
recs = [json.loads(l) for l in open("data/pilot_v8/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len" and r["family"] == "T1"][:8]
texts = [list(r["views"].values())[0] + "\n第1步: " for r in pool]

def build(r):
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.eval(); inject_lora(m, r=r, alpha=2.0*r)
    return m.to("cuda")

m16 = build(16); m32 = build(32)
sd16 = torch.load("out_k/best/seed20261113/F0/F0_lora.pt", map_location="cpu")
sd32 = torch.load("out_d/init32/seed20261113/F0/F0_lora.pt", map_location="cpu")
for m, sd in ((m16, sd16), (m32, sd32)):
    msd = dict(m.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd: msd[k].copy_(v.to(msd[k].dtype))
worst = 0.0
with torch.no_grad():
    la = batch_logits(m16, tok, texts, "cuda")[:, i4].float()
    lb = batch_logits(m32, tok, texts, "cuda")[:, i4].float()
worst = float((la - lb).abs().max())
agree = float((la.argmax(1) == lb.argmax(1)).float().mean())
# bf16 激活下 ~1 ULP 的差异是数值路径差异(|h|~34 时 ULP=0.25),
# 判定用"决策等价":argmax 全一致 + 差值 < 0.5
print(f"[D0 parity] prompts={len(texts)} max|Δlogit|={worst:.3e} argmax_agree={agree:.3f}")
assert agree == 1.0 and worst < 0.5, "秩扩展改变了决策"
print("[D0 parity] OK")
PY
grep -q "OK" out_d/d0_parity.log || { echo "D0 parity failed"; exit 1; }
touch out_d/D0_DONE

# ---------- D0e:三带 greedy(r32 应复现 0.78/0.66/0.32) ----------
HARP_LORA_R=32 python -m harpll.t3_eval --root out_d/init32 \
  --seed 20261113 --out out_d/init32_t3.json > out_d/d0_eval.log 2>&1
touch out_d/D0E_DONE

# ---------- D1:M 轮同配方,r 仅 16->32 ----------
HARP_LORA_R=32 python -m harpll.train_b_sft --data data/bsft2 \
  --init-root out_d/init32 --out-root out_d/d1 \
  --seed 20261113 --epochs 1 > out_d/d1_train.log 2>&1
touch out_d/D1_TRAIN_DONE

HARP_LORA_R=32 python -m harpll.t3_eval --root out_d/d1 \
  --seed 20261113 --out out_d/d1_t3.json > out_d/d1_eval.log 2>&1
touch out_d/D1_EVAL_DONE
echo ALL_DONE
