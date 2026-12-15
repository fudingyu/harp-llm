# -*- coding: utf-8 -*-
"""attention 反向 kernel 单元对拍(合成数据, T=8 B=1 heads=2 hd=4)。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, szbuf_n, cdiv)

T, B, HEADS, HD = 8, 1, 2, 4
D = HEADS * HD  # 8
ROW = 3 * D

g = GpuKernels(pick_vulkan_adapter().request_device_sync())
rng = np.random.default_rng(3)

qkv = rng.normal(0, 0.5, (B * T, ROW)).astype(np.float32)
dout = rng.normal(0, 0.3, (B * T, D)).astype(np.float32)

qkv_b = g.buf(qkv)
dout_b = g.buf(dout)
out_b = g.buf(nbytes=B * T * D * 4)
pmat_b = g.buf(nbytes=B * HEADS * T * T * 4)
sz = szbuf_n([T, D, HEADS, HD, B])

# ---- 前向 ----
g.run("attn_fwd", [qkv_b, out_b, pmat_b, sz], (cdiv(T, 64), HEADS, B))
P_gpu = g.read(pmat_b, B * HEADS * T * T).reshape(B, HEADS, T, T).transpose(0, 2, 1, 3)
out_gpu = g.read(out_b, B * T * D).reshape(B, T, D)

# numpy 前向
q = qkv[:, :D].reshape(B, T, HEADS, HD)
k = qkv[:, D:2 * D].reshape(B, T, HEADS, HD)
v = qkv[:, 2 * D:].reshape(B, T, HEADS, HD)
s = np.einsum("bphd,bthd->bpht", q, k) / np.float32(np.sqrt(HD))
s = s - s.max(-1, keepdims=True)
mask = np.triu(np.ones((T, T), bool), 1)[None, :, None, :]
e = np.exp(np.where(mask, np.float32(-1e30), s)).astype(np.float32)
Pm = (e / e.sum(-1, keepdims=True)).astype(np.float32)
att_ref = np.einsum("bpht,bthd->bphd", Pm, v).reshape(B, T, D)

print("fwd P  max|Δ| =", np.abs(P_gpu - Pm).max())
print("fwd out max|Δ| =", np.abs(out_gpu - att_ref).max())

# ---- 反向(dP/rowsum → dqkv) ----
dp_b = g.buf(nbytes=B * HEADS * T * T * 4)
rowsum_b = g.buf(nbytes=B * HEADS * T * 4)
dqkv_b = g.buf(nbytes=B * T * ROW * 4)
g.run("attn_dp", [pmat_b, dout_b, qkv_b, dp_b, rowsum_b, sz], (cdiv(T, 64), HEADS, B))
dp_after_dp = g.read(dp_b, B * HEADS * T * T).reshape(B, HEADS, T, T)
g.run("attn_dv", [pmat_b, dout_b, dqkv_b, sz], (cdiv(T, 64), HEADS, B))
g.run("attn_dq", [pmat_b, dp_b, rowsum_b, qkv_b, dqkv_b, sz], (cdiv(T, 64), HEADS, B))
g.run("attn_dk", [pmat_b, dp_b, rowsum_b, qkv_b, dqkv_b, sz], (cdiv(T, 64), HEADS, B))

dp_gpu = g.read(dp_b, B * HEADS * T * T).reshape(B, HEADS, T, T).transpose(0, 2, 1, 3)
print("dp 双读差:", np.abs(g.read(dp_b, B * HEADS * T * T).reshape(B, HEADS, T, T) - dp_after_dp).max())
print("dp_after_dp[0,0][:2]:", dp_after_dp[0, 0][:2].tolist())
rowsum_gpu = g.read(rowsum_b, B * HEADS * T).reshape(B, HEADS, T).transpose(0, 2, 1)
# (GPU rowsum 布局 [(b*H+h)*T+p] 与 (B,H,T) 一致)
dqkv_gpu = g.read(dqkv_b, B * T * ROW).reshape(B, T, ROW)

# numpy 反向
dP = np.einsum("bphd,bthd->bpht", dout.reshape(B, T, HEADS, HD), v).astype(np.float32)
rowsum_ref = (dP * Pm).sum(-1).astype(np.float32)
dS = (Pm * (dP - rowsum_ref[..., None])).astype(np.float32)
dQ = np.einsum("bpht,bthd->bphd", dS, k).reshape(B, T, D)
dK = np.einsum("bpht,bphd->bthd", dS, q).reshape(B, T, D)
dV = np.einsum("bpht,bphd->bthd", Pm, dout.reshape(B, T, HEADS, HD)).reshape(B, T, D)
dqkv_ref = np.concatenate([dQ, dK, dV], axis=2)

print("bwd dP    max|Δ| =", np.abs(dp_gpu - dP).max())
print("dP GPU[0,0]:", dp_gpu[0, 0].tolist())
print("dP np [0,0]:", dP[0, 0].tolist())
print("dP GPU[0,0].T:", dp_gpu[0, 0].T.tolist())
print("bwd rowsum max|Δ| =", np.abs(rowsum_gpu - rowsum_ref).max())
print("bwd dQ    max|Δ| =", np.abs(dqkv_gpu[:, :, :D] - dQ).max())
print("bwd dK    max|Δ| =", np.abs(dqkv_gpu[:, :, D:2 * D] - dK).max())
print("bwd dV    max|Δ| =", np.abs(dqkv_gpu[:, :, 2 * D:] - dV).max())
