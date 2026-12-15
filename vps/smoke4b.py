# -*- coding: utf-8 -*-
"""4B 预飞:能加载 + LoRA 命中 + 一次 8 条前向不 OOM。"""
import torch
from transformers import AutoModelForCausalLM

from harpll.o1_gate2 import HF_DIR, inject_lora
from harpll.t1_value import load_tok, _a_ids
from harpll.train_t3_grpo import batch_logits, idx4_tensor

m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
n = inject_lora(m, r=16, alpha=32)
trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
print(f"[4B] hf={HF_DIR}")
print(f"[4B] lora modules={n} trainable={trainable/1e6:.2f}M", flush=True)
m.to("cuda").eval()

tok = load_tok()
aid = _a_ids(tok)
texts = ["网格 7x7 起点(1,1) 目标(5,5)\n第1步: "] * 8
lg = batch_logits(m, tok, texts, "cuda")[:, idx4_tensor(aid, "cuda")]
print(f"[4B] logits={tuple(lg.shape)} max|.|={float(lg.abs().max()):.2f}",
      flush=True)
print(f"[4B] peak_mem={torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
      flush=True)
print("[4B] OK")
