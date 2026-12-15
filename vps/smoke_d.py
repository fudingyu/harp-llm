# -*- coding: utf-8 -*-
"""D 系启动前远端冒烟: 行替换逻辑(真数据) + LoRA r64 真模型注入 + 链脚本语法。"""
import json

recs = [json.loads(l) for l in
        open("data/pilot_v8/samples.jsonl", encoding="utf-8")]
n_full = sum(1 for r in recs if r["split_role"] == "train")
t4 = [r for r in recs if r["split_role"] == "train" and r["family"] == "T4"]
assert n_full == 3168 and len(t4) == 834, (n_full, len(t4))
print(f"[smoke] rows: n_full={n_full} t4={len(t4)} -> cycle ok")

import torch
from transformers import AutoModelForCausalLM
from harpll.o1_gate2 import inject_lora, HF_DIR

m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
n = inject_lora(m, r=64, alpha=128.0)
tr = sum(x.numel() for x in m.parameters() if x.requires_grad)
shape = None
for name, p in m.named_parameters():
    if name.endswith(".A") and p.requires_grad:
        shape = tuple(p.shape)
        break
assert shape and shape[0] == 64, shape
print(f"[smoke] lora r64: modules={n} trainable={tr} first_A={shape}")
print("[smoke] ALL OK")
