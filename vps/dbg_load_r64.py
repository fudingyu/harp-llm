# -*- coding: utf-8 -*-
"""验证 r64 ckpt 能被修补后的注入+装载逻辑接受(CPU 侧,不动 GPU)。"""
import torch
from transformers import AutoModelForCausalLM
from harpll.o1_gate2 import inject_lora, HF_DIR

m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
m.eval()
inject_lora(m, r=64)
sd = torch.load("out_d_r64/seed20261113/F0/F0_lora.pt", map_location="cpu")
msd = dict(m.named_parameters())
miss = 0
with torch.no_grad():
    for k, v in sd.items():
        if k in msd:
            assert msd[k].shape == v.shape, (k, msd[k].shape, v.shape)
            msd[k].copy_(v.to(msd[k].dtype))
        else:
            miss += 1
print(f"LOAD_OK params={len(sd)} unmatched={miss}")
