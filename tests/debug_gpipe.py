# -*- coding: utf-8 -*-
"""全 GPU 梯度管线对拍:emb_lookup / onehot+matmul_t(=np.add.at) / sqsum / attn_dp_bmm。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll import vk_pilot as vp
from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, VkModel, cdiv,
                             Workspace, VkTinyTrainer, szbuf, szbuf_n)
from harpll import vk_eval

g = GpuKernels(pick_vulkan_adapter().request_device_sync())
data = vk_eval._load("out/pilot_v2")
tok = data["tok"]
train = data["train"][:8]
D, L, CTX = 256, 4, 384

m = VkModel(g, len(tok.itos), D, L, CTX)
ws = Workspace(g, m, 8)
tr = VkTinyTrainer(m, ws, 8)
V = len(tok.itos)

ids, T, ap, tl = vp.make_batch(tok, train, ["nl"] * 8, CTX)
rows = 8 * T
ids_u32 = np.asarray(ids, dtype=np.uint32)

# ---- 1) emb_lookup vs host ----
ids_buf = g.buf(ids_u32)
x_gpu = g.buf(nbytes=rows * D * 4)
g.run("emb_lookup", [ids_buf, m.wbuf["emb"], m.pe_buf, x_gpu,
                     szbuf(rows, D, T)], (cdiv(rows * D, 64),))
x_got = g.read(x_gpu, rows * D).reshape(rows, D)
x_ref = (m.host_params["emb"][np.asarray(ids, dtype=np.int64)]
         + np.tile(m.pe[:T], (8, 1))).astype(np.float32)
print("emb_lookup 逐位:", np.array_equal(x_got, x_ref.reshape(rows, D)),
      " max|Δ|=", np.abs(x_got - x_ref).max())

# ---- 2) onehot + matmul_t vs np.add.at ----
rng = np.random.default_rng(5)
dx0 = rng.standard_normal((rows, D)).astype(np.float32) * 0.1
dxb = g.buf(dx0)
oh = g.buf(nbytes=rows * V * 4)
dEmb_gpu = g.buf(nbytes=V * D * 4)
g.run("onehot", [ids_buf, oh, szbuf(rows, V)], (cdiv(rows * V, 64),))
g.run("matmul_t", [oh, dxb, dEmb_gpu, szbuf(V, rows, D)],
      (cdiv(D, 16), cdiv(V, 16)))
dEmb_got = g.read(dEmb_gpu, V * D).reshape(V, D)
dEmb_ref = np.zeros_like(m.host_params["emb"])
np.add.at(dEmb_ref, np.asarray(ids, dtype=np.int64), dx0)
print("dEmb 逐位:", np.array_equal(dEmb_got, dEmb_ref),
      " max|Δ|=", np.abs(dEmb_got - dEmb_ref).max())

# ---- 3) sqsum vs host f64 ----
partials = []
total_elems = 0
bufs = [dxb, oh]
offs = []
pc = 64
n_all = 0
for b in bufs:
    pass
# 对 dx0 与 dEmb_gpu 两个真实梯度量级 buffer 测
sqbuf = g.buf(nbytes=((rows * D + 63) // 64 + (V * D + 63) // 64 + 4) * 4)
off = 0
for nm, buf, n in (("dx0", dxb, rows * D), ("dEmb", dEmb_gpu, V * D)):
    chunks = (n + 63) // 64
    g.run("sqsum", [buf, sqbuf, szbuf(n, pc, off)], (chunks,))
    offs.append((nm, off, chunks, n))
    off += chunks
arr = g.read(sqbuf, off)
ok_all = True
for nm, o, ch, n in offs:
    seg = np.float64(arr[o:o + ch]).sum()
    # host 参照:f64 平方和
    if nm == "dx0":
        ref = float(np.float64((dx0.astype(np.float64) ** 2).sum()))
        got_host = float(np.float64((dx0 ** 2).sum()))
    else:
        ref = float(np.float64((dEmb_ref.astype(np.float64) ** 2).sum()))
        got_host = float(np.float64((dEmb_ref ** 2).sum()))
    rel = abs(seg - ref) / (abs(ref) + 1e-12)
    ok = rel < 1e-3
    ok_all = ok_all and ok
    print(f"sqsum[{nm}]: gpu={seg:.6e} host_f64={ref:.6e} 相对差={rel:.2e} {'OK' if ok else 'BAD'}")

# ---- 4) attn_dp_bmm vs attn_dp ----
T2 = 247
qkv = (rng.standard_normal((8 * T2, 3 * D)) * 0.1).astype(np.float32)
dout = (rng.standard_normal((8 * T2, D)) * 0.1).astype(np.float32)
pmat = np.zeros((8 * 4 * T2 * T2,), np.float32)
dp1 = np.full((8 * 4 * T2 * T2,), -7.0, np.float32)
dp2 = np.full_like(dp1, -7.0)
qkvb, doutb = g.buf(qkv), g.buf(dout)
pm_b = g.buf(pmat)
dp1b, dp2b = g.buf(dp1), g.buf(dp2)
sz = szbuf_n([T2, D, 4, D // 4, 8])
g.run("attn_dp", [pm_b, doutb, qkvb, dp1b, rs1b := g.buf(np.zeros(8 * 4 * T2, np.float32)), sz],
      ((T2 + 63) // 64, 4, 8))
g.run("attn_dp_bmm", [doutb, qkvb, dp2b, sz],
      (cdiv(T2, 16), cdiv(T2, 16), 32))
g.flush()
a = g.read(dp1b, 8 * 4 * T2 * T2)
b2 = g.read(dp2b, 8 * 4 * T2 * T2)
# 只比下三角(p>=t)——v1 上三角不写(残留 -7),bmm 写 0
tri = np.tile(np.tril(np.ones((T2, T2)), 0).reshape(1, T2, T2), (32, 1, 1)).reshape(-1).astype(bool)
print("attn_dp_bmm 下三角逐位:", np.array_equal(a[tri], b2[tri]),
      " 下三角 max|Δ|=", np.abs(a[tri] - b2[tri]).max())

# ---- 5) attn_fwd v1 vs 三拆 逐位 + 计时 ----
import time
T3 = 247
qkv3 = (rng.standard_normal((8 * T3, 3 * D)) * 0.1).astype(np.float32)
att1 = np.zeros((8 * T3, D), np.float32)
att2 = np.zeros_like(att1)
pm1 = np.zeros((8 * 4 * T3 * T3,), np.float32)
pm2 = np.zeros_like(pm1)
qkv3b, a1b, a2b = g.buf(qkv3), g.buf(att1), g.buf(att2)
pm1b, pm2b = g.buf(pm1), g.buf(pm2)
sz3 = szbuf_n([T3, D, 4, D // 4, 8])
grid1 = ((T3 + 63) // 64, 4, 8)
# v1
g.run("attn_fwd", [qkv3b, a1b, pm1b, sz3], grid1)
g.flush()
# 三拆
g.run("attn_scores", [qkv3b, pm2b, sz3], ((T3 + 63) // 64, T3, 32))
g.run("attn_softmax", [pm2b, sz3], ((T3 + 63) // 64, 4, 8))
g.run("attn_out", [pm2b, qkv3b, a2b, sz3], ((T3 + 63) // 64, D // 4, 32))
g.flush()
a_att = g.read(a1b, 8 * T3 * D)
b_att = g.read(a2b, 8 * T3 * D)
pm_a = g.read(pm1b, 8 * 4 * T3 * T3)
pm_b = g.read(pm2b, 8 * 4 * T3 * T3)
print("attn out 逐位:", np.array_equal(a_att, b_att), " max|Δ|=", np.abs(a_att - b_att).max())
print("attn pmat 逐位:", np.array_equal(pm_a, pm_b), " max|Δ|=", np.abs(pm_a - pm_b).max())

# 计时:插桩模式(与外部审查同法)
dummy2 = g.buf(np.zeros(4, np.float32))
def sync_ms(fn, R=4):
    ts = []
    for _ in range(R):
        t0 = time.perf_counter()
        fn()
        g.flush()
        g.read(dummy2, 1)
        ts.append((time.perf_counter() - t0) * 1000)
    return ts
t_v1 = sync_ms(lambda: g.run("attn_fwd", [qkv3b, a1b, pm1b, sz3], grid1))
def three():
    g.run("attn_scores", [qkv3b, pm2b, sz3], ((T3 + 63) // 64, T3, 32))
    g.run("attn_softmax", [pm2b, sz3], ((T3 + 63) // 64, 4, 8))
    g.run("attn_out", [pm2b, qkv3b, a2b, sz3], ((T3 + 63) // 64, D // 4, 32))
t_3 = sync_ms(three)
print(f"attn 单层 T={T3}: v1 {min(t_v1):.1f}ms  三拆 {min(t_3):.1f}ms  (取最小, ×4 层)")

print("done")
