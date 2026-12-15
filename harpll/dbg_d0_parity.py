# -*- coding: utf-8 -*-
"""D0 等价性诊断 v3:判断 0.3 的差异是"秩扩展"还是"前向非确定"。"""
import torch
from transformers import AutoModelForCausalLM
from harpll.o1_gate2 import inject_lora, HF_DIR
from harpll.t1_value import load_tok

sd16 = torch.load("out_k/best/seed20261113/F0/F0_lora.pt", map_location="cpu")
sd32 = torch.load("out_d/init32/seed20261113/F0/F0_lora.pt", map_location="cpu")


def build(r, sd):
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.eval()
    inject_lora(m, r=r, alpha=2.0 * r)
    msd = dict(m.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
    return m.to("cuda")


m16a = build(16, sd16)
m32 = build(32, sd32)
m16b = build(16, sd16)          # 同权重重建:若与 m16a 不同 => 前向非确定

tok = load_tok()
ids = tok(["网格 7x7 起点(1,1) 目标(5,5)"], return_tensors="pt")["input_ids"].to("cuda")


def hid(m):
    with torch.no_grad():
        return m.model(input_ids=ids).last_hidden_state.float()


h16a, h16b, h32 = hid(m16a), hid(m16b), hid(m32)
print(f"[same r16 twice] max|Δ|={float((h16a-h16b).abs().max()):.3e}")
print(f"[r16 vs r32]     max|Δ|={float((h16a-h32).abs().max()):.3e}")
print(f"[scale] |h16a|max={float(h16a.abs().max()):.2f}")

# 关掉低精度 matmul,再试一次(若差异消失 => 数值路径问题,不影响 greedy)
torch.backends.cuda.matmul.allow_tf32 = False
try:
    torch.set_float32_matmul_precision("highest")
except Exception as e:
    print("precision set failed", e)
h16c, h32c = hid(m16a), hid(m32)
print(f"[tf32 off] r16 vs r32 max|Δ|={float((h16c-h32c).abs().max()):.3e}")
