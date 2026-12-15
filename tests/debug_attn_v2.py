# -*- coding: utf-8 -*-
"""attn_dv/dq/dk v2(并行度改造)对拍 + 端到端 backward 计时。
门 1:v1 vs v2 输出逐位一致(累加顺序不变)。
门 2:backward 总时长(v2 热切换前后对比,需配 vk_pilot 调用点改动)。"""
import os
import sys
import time
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll import vk_pilot as vp
from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, VkModel,
                             Workspace, VkTinyTrainer, ce_host)
from harpll import vk_eval

T, d, hd, B, heads = 247, 256, 64, 8, 4
rows = B * T
g = GpuKernels(pick_vulkan_adapter().request_device_sync())
rng = np.random.default_rng(11)

# ---- 门 1:v1 vs v2 逐位一致 ----
sz = vp.szbuf_n([T, d, heads, hd, B])
pm = rng.random((B, heads, T, T)).astype(np.float32)
mask = np.tril(np.ones((T, T), bool))
pm[:, :, ~mask] = 0.0
pm = pm / np.maximum(pm.sum(axis=-1, keepdims=True), 1e-9)
dp = (rng.standard_normal((B, heads, T, T)) * 0.01).astype(np.float32)
dp[:, :, ~mask] = 0.0
rs = (dp * pm).sum(axis=-1)
qkv = (rng.standard_normal((rows, 3 * d)) * 0.1).astype(np.float32)
dout = (rng.standard_normal((rows, d)) * 0.1).astype(np.float32)

pmatb, dpb, rsb, qkvb, doutb = g.buf(pm.reshape(-1)), g.buf(dp.reshape(-1)), \
    g.buf(rs.reshape(-1)), g.buf(qkv), g.buf(dout)
dqkv_v1 = g.buf(np.zeros((rows, 3 * d), np.float32))
dqkv_v2 = g.buf(np.zeros((rows, 3 * d), np.float32))

grid_v1 = ((T + 63) // 64, heads, B)
grid_v2 = ((T + 63) // 64, hd, B * heads)

# attn_dv(签名 pmat, dout, dqkv, sz)
g.run("attn_dv", [pmatb, doutb, dqkv_v1, sz], grid_v1)
g.run("attn_dv2", [pmatb, doutb, dqkv_v2, sz], grid_v2)
g.flush()
a, b2 = g.read(dqkv_v1, rows * 3 * d), g.read(dqkv_v2, rows * 3 * d)
print(f"attn_dv: v1==v2 逐位 {np.array_equal(a, b2)}  max|Δ|={np.abs(a - b2).max():.2e}")
assert np.array_equal(a, b2)
g.dev.queue.write_buffer(dqkv_v1, 0, np.zeros((rows, 3 * d), np.float32))
g.dev.queue.write_buffer(dqkv_v2, 0, np.zeros((rows, 3 * d), np.float32))

# attn_dq / attn_dk(签名 pmat, dp, rowsum, qkv, dqkv, sz)
for name in ("attn_dq", "attn_dk"):
    g.run(name, [pmatb, dpb, rsb, qkvb, dqkv_v1, sz], grid_v1)
    g.run(name + "2", [pmatb, dpb, rsb, qkvb, dqkv_v2, sz], grid_v2)
    g.flush()
    a, b2 = g.read(dqkv_v1, rows * 3 * d), g.read(dqkv_v2, rows * 3 * d)
    print(f"{name}: v1==v2 逐位 {np.array_equal(a, b2)}  max|Δ|={np.abs(a - b2).max():.2e}")
    assert np.array_equal(a, b2)
    g.dev.queue.write_buffer(dqkv_v1, 0, np.zeros((rows, 3 * d), np.float32))
    g.dev.queue.write_buffer(dqkv_v2, 0, np.zeros((rows, 3 * d), np.float32))

print("PASS: three kernels v1==v2 bitwise")

# ---- 门 2:端到端 backward 计时(当前代码路径) ----
D, L, CTX, BATCH, LR = 256, 4, 384, 8, 1e-4
data = vk_eval._load("out/pilot_v2")
tok = data["tok"]; train = data["train"]
m = VkModel(g, len(tok.itos), D, L, CTX)
ws = Workspace(g, m, BATCH); tr = VkTinyTrainer(m, ws, BATCH)
order = list(range(len(train))); random.Random(1).shuffle(order)
recs_b = train[:8]; views = ["nl"] * 8
ids, T2, ap, tl = vp.make_batch(tok, recs_b, views, CTX)
rows2 = 8 * T2; V = len(tok.itos)

lg, acts, xf = tr.forward(ids, T2, 8, save=True)
lp = g.read(lg, rows2 * V).reshape(rows2, -1)
loss, dlog = ce_host(lp, np.array(ids), ap, tl, V)
g.flush()

t0 = time.perf_counter()
for _ in range(3):
    tr.backward(acts, dlog, rows2, T2, 8)
    g.flush()
print(f"backward(当前代码路径) {(time.perf_counter() - t0) / 3 * 1000:.0f} ms")
