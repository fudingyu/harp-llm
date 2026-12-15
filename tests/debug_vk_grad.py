# -*- coding: utf-8 -*-
"""vk_pilot 反向链路逐缓冲对拍:numpy 手写反向 vs GPU 每个中间量。

用法: python tests/debug_vk_grad.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")
import wgpu  # noqa: E402

from harpll.vk_pilot import (VkModel, Workspace, VkTinyTrainer, GpuKernels,
                             pick_vulkan_adapter, ce_host, szbuf, szbuf_n,
                             sinusoid_table)

d, L, V, T, B = 32, 2, 275, 24, 1
H = 4
HD = d // H

adapter = pick_vulkan_adapter()
g = GpuKernels(adapter.request_device_sync())

tok_stub = type("T", (), {"itos": ["<pad>"] * V})
m = VkModel(g, V, d, L, 64)
ws = Workspace(g, m, B)
tr = VkTinyTrainer(m, ws, B)

rng = np.random.default_rng(0)
ids = rng.integers(4, V, size=B * T).tolist()
ans_pos = [T - 6]
tgt_lens = [4]

# ---- GPU 前向 ----
logits_buf, acts, xf = tr.forward(ids, T, B, save=True)
rows = B * T
logits = g.read(logits_buf, rows * V).reshape(rows, V)

# ---- numpy 前向参考(与 WGSL 同公式) ----
P0 = {nm: m.host_params[nm] for nm in m.names}
pe = sinusoid_table(T, d)
ref = {}


def ln_f(x, gg, bb):
    mu = x.mean(-1, keepdims=True, dtype=np.float32)
    var = ((x - mu) ** 2).mean(-1, keepdims=True, dtype=np.float32)
    return ((x - mu) / np.sqrt(var + np.float32(1e-5)) * gg + bb).astype(np.float32), mu, np.float32(1) / np.sqrt(var + np.float32(1e-5))


def gelu_f(x):
    c = np.float32(np.sqrt(2 / np.pi))
    return (0.5 * x * (1 + np.tanh(c * (x + np.float32(0.044715) * x ** 3)))).astype(np.float32)


x = (P0["emb"][np.array(ids)] + pe).astype(np.float32)
ref["x_in0"] = x
for i in range(L):
    p = f"L{i}."
    y1, mu1, inv1 = ln_f(x, P0[p + "ln1g"], P0[p + "ln1b"])
    ref[f"y1_{i}"] = y1
    qkv = y1 @ P0[p + "wqkv"] + P0[p + "bqkv"]
    ref[f"qkv_{i}"] = qkv
    q = qkv[:, :d].reshape(T, H, HD)
    k = qkv[:, d:2 * d].reshape(T, H, HD)
    v = qkv[:, 2 * d:].reshape(T, H, HD)
    s = np.einsum("phd,thd->pht", q, k) / np.float32(np.sqrt(HD))
    Pmat = np.where(np.triu(np.ones((T, T), bool), 1)[:, None, :],
                    np.float32(0), np.exp(s - s.max(-1, keepdims=True)))
    Pmat = (Pmat / Pmat.sum(-1, keepdims=True)).astype(np.float32)
    ref[f"P_{i}"] = np.ascontiguousarray(Pmat.transpose(1, 0, 2).reshape(-1))  # [h,T,T] 平铺
    att = np.einsum("pht,thd->phd", Pmat, v).reshape(T, d).astype(np.float32)
    ref[f"att_{i}"] = att
    o = att @ P0[p + "wo"] + P0[p + "bo"]
    x1 = (x + o).astype(np.float32)
    ref[f"x2_{i}"] = x1
    y2, mu2, inv2 = ln_f(x1, P0[p + "ln2g"], P0[p + "ln2b"])
    ref[f"y2_{i}"] = y2
    f_pre = y2 @ P0[p + "wfc"] + P0[p + "bfc"]
    ref[f"f_pre_{i}"] = f_pre
    fg = gelu_f(f_pre)
    ref[f"fg_{i}"] = fg
    o2 = fg @ P0[p + "wproj"] + P0[p + "bproj"]
    x = (x1 + o2).astype(np.float32)
xf_ref, muf, invf = ln_f(x, P0["lnfg"], P0["lnfb"])
ref["xf"] = xf_ref
logits_ref = xf_ref @ P0["head_w"].T
ref["logits"] = logits_ref.reshape(-1)


def cmp(name, gpu_flat, ref_flat, tag=""):
    gpu_flat = np.asarray(gpu_flat).reshape(-1)
    ref_flat = np.asarray(ref_flat).reshape(-1)
    dl = np.abs(gpu_flat - ref_flat).max()
    sc = np.abs(ref_flat).max() + 1e-8
    status = "OK " if dl < 5e-4 * max(sc, 1) else "BAD"
    print(f"  {status} {name:<18} max|Δ|={dl:.3e} (|ref|max={sc:.3e})")
    return dl < 5e-4 * max(sc, 1)


print("== 前向逐缓冲 ==")
all_ok = True
all_ok &= cmp("logits", logits, ref["logits"])
for i in range(L):
    all_ok &= cmp(f"y1_{i}", g.read(acts[f"L{i}"]["y1"], rows * d), ref[f"y1_{i}"])
    all_ok &= cmp(f"qkv_{i}", g.read(acts[f"L{i}"]["qkv"], rows * 3 * d), ref[f"qkv_{i}"])
    all_ok &= cmp(f"P_{i}", g.read(acts[f"L{i}"]["pmat"], H * T * T), ref[f"P_{i}"])
    all_ok &= cmp(f"att_{i}", g.read(acts[f"L{i}"]["att"], rows * d), ref[f"att_{i}"])
    all_ok &= cmp(f"x2_{i}", g.read(acts[f"L{i}"]["x2"], rows * d), ref[f"x2_{i}"])
    all_ok &= cmp(f"y2_{i}", g.read(acts[f"L{i}"]["y2"], rows * d), ref[f"y2_{i}"])
    all_ok &= cmp(f"fg_{i}", g.read(acts[f"L{i}"]["fg"], rows * 3 * d), ref[f"fg_{i}"])
all_ok &= cmp("xf", g.read(xf, rows * d), ref["xf"])
print("前向:", "PASS" if all_ok else "FAIL")

# ---- host CE → dLogits ----
loss, dlog = ce_host(logits, np.array(ids), ans_pos, tgt_lens, V)
print(f"\n== host CE loss={loss:.4f} ==")

# ---- GPU 反向 ----
dx0 = tr.backward(acts, dlog, rows, T, B)

# ---- numpy 反向参考 ----
dlogits = dlog.reshape(rows, V)
dxf = dlogits @ P0["head_w"]
ref["dxf"] = dxf.reshape(-1)
dlnfg = np.zeros(d, np.float32)
dlnfb = np.zeros(d, np.float32)
xhat = (x - muf) * invf
dlnfg = (dxf * xhat).sum(0)
dlnfb = dxf.sum(0)
dxhat = dxf * P0["lnfg"]
dx = invf * (dxhat - dxhat.mean(-1, keepdims=True)
             - xhat * (dxhat * xhat).mean(-1, keepdims=True))
dx = dx.astype(np.float32)


def ln_bwd_ref(dy, x, gg, mu, inv):
    xhat = (x - mu) * inv
    dxhat = dy * gg
    dx = (inv * (dxhat - dxhat.mean(-1, keepdims=True)
                 - xhat * (dxhat * xhat).mean(-1, keepdims=True))).astype(np.float32)
    dgamma = (dy * xhat).sum(0).astype(np.float32)
    dbeta = dy.sum(0).astype(np.float32)
    return dx, dgamma, dbeta


for i in reversed(range(L)):
    p = f"L{i}."
    # MLP
    dWproj = (ref[f"fg_{i}"].T @ dx).astype(np.float32)
    dbproj = dx.sum(0).astype(np.float32)
    dfg = (dx @ P0[p + "wproj"].T).astype(np.float32)
    c = np.float32(np.sqrt(2 / np.pi))
    u = ref[f"f_pre_{i}"]
    t = np.tanh(c * (u + np.float32(0.044715) * u ** 3))
    dg = (dfg * (0.5 * (1 + t) + 0.5 * u * (1 - t * t) * c *
                 (1 + 3 * np.float32(0.044715) * u * u))).astype(np.float32)
    dWfc = (ref[f"y2_{i}"].T @ dg).astype(np.float32)
    dbfc = dg.sum(0).astype(np.float32)
    dh2 = (dg @ P0[p + "wfc"].T).astype(np.float32)
    dx1_ln, dln2g, dln2b = ln_bwd_ref(dh2, ref[f"x2_{i}"], P0[p + "ln2g"],
                                      ref[f"y2_{i}"] * 0 + 0, 0) if False else (None, None, None)
    # ln2 反向(用 y2 里的 mu/inv —— 需要重新计算)
    mu2 = ref[f"y2_{i}"][:, :d] * 0  # 占位
    # 直接从 x2 计算
    mu2 = ref[f"x2_{i}"].mean(-1, keepdims=True, dtype=np.float32)
    inv2 = np.float32(1) / np.sqrt(((ref[f"x2_{i}"] - mu2) ** 2).mean(-1, keepdims=True, dtype=np.float32) + np.float32(1e-5))
    dx1_ln, dln2g, dln2b = ln_bwd_ref(dh2, ref[f"x2_{i}"], P0[p + "ln2g"], mu2, inv2)
    dx1 = (dx + dx1_ln).astype(np.float32)
    ref[f"dx1_{i}"] = dx1
    ref[f"dh2_{i}"] = dh2
    ref[f"dg_{i}"] = dg
    ref[f"dfg_{i}"] = dfg
    ref[f"dWproj_{i}"] = dWproj.reshape(-1)
    ref[f"dwfc_{i}"] = dWfc.reshape(-1)
    ref[f"dln2g_{i}"] = dln2g
    ref[f"dln2b_{i}"] = dln2b
    # attention 分支
    dWo = (ref[f"att_{i}"].T @ dx1).astype(np.float32)
    dbo = dx1.sum(0).astype(np.float32)
    datt = (dx1 @ P0[p + "wo"].T).astype(np.float32)
    Pm = ref[f"P_{i}"].reshape(H, T, T)
    q = ref[f"qkv_{i}"][:, :d].reshape(T, H, HD)
    k = ref[f"qkv_{i}"][:, d:2 * d].reshape(T, H, HD)
    vv = ref[f"qkv_{i}"][:, 2 * d:].reshape(T, H, HD)
    dout = datt.reshape(T, H, HD)
    dV = np.einsum("htp,phd->thd", Pm, dout).reshape(T, d)
    dP = np.einsum("phd,thd->htp", dout, vv).astype(np.float32)
    rowsum = (dP * Pm).sum(-1, keepdims=True)
    dS = (Pm * (dP - rowsum)).astype(np.float32)
    dQ = np.einsum("htp,thd->phd", dS, k).reshape(T, d)
    dK = np.einsum("htp,phd->thd", dS, q).reshape(T, d)
    dqkv = np.concatenate([dQ, dK, dV], axis=1).astype(np.float32)
    ref[f"dqkv_{i}"] = dqkv.reshape(-1)
    dWqkv = (ref[f"y1_{i}"].T @ dqkv).astype(np.float32)
    dbqkv = dqkv.sum(0).astype(np.float32)
    dh1 = (dqkv @ P0[p + "wqkv"].T).astype(np.float32)
    mu1 = ref[f"x_in{i}"] if False else None
    mu1 = (ref[f"y1_{i}"] * 0) if False else None
    dx0_ln, dln1g, dln1b = ln_bwd_ref(dh1, ref[f"x_in0"] if i == 0 else ref[f"x2_{i-1}"],
                                      P0[p + "ln1g"],
                                      *(lambda xx: ((xx.mean(-1, keepdims=True, dtype=np.float32)),
                                                    np.float32(1) / np.sqrt(((xx - xx.mean(-1, keepdims=True, dtype=np.float32)) ** 2).mean(-1, keepdims=True, dtype=np.float32) + np.float32(1e-5))))(
                                          ref[f"x_in0"] if i == 0 else ref[f"x2_{i-1}"]))
    dx0 = (dx1 + dx0_ln).astype(np.float32)
    ref[f"dx0_{i}"] = dx0
    ref[f"dWqkv_{i}"] = dWqkv.reshape(-1)
    ref[f"dwo_{i}"] = dWo.reshape(-1)
    ref[f"dbqkv_{i}"] = dbqkv
    ref[f"dln1g_{i}"] = dln1g
    dx = dx0
# emb 梯度
dEmb = np.zeros_like(P0["emb"])
np.add.at(dEmb, np.array(ids), dx)
ref["dEmb"] = dEmb.reshape(-1)
ref["dhead_w"] = (dlogits.T @ ref["xf"]).reshape(-1)

print("\n== 反向逐缓冲 ==")
for i in reversed(range(L)):
    p = f"L{i}."
    dqkv_gpu = g.read(ws.dqkv[i], rows * 3 * d)
    cmp(f"dqkv_{i}", dqkv_gpu, ref[f"dqkv_{i}"])
    cmp(f"dwqkv_{i}", g.read(m.gbuf[p + "wqkv"], m.n(p + "wqkv")), ref[f"dWqkv_{i}"])
    cmp(f"dwfc_{i}", g.read(m.gbuf[p + "wfc"], m.n(p + "wfc")), ref[f"dwfc_{i}"])
    cmp(f"dln2g_{i}", g.read(m.gbuf[p + "ln2g"], d), ref[f"dln2g_{i}"])
    if i == 0:
        cmp("dx0", dx0, ref[f"dx0_{i}"])
print("完成")

print("== 反向逐环(dx0 链路) ==")
for i in reversed(range(L)):
    p = f"L{i}."
    tr_dbg = tr.trace[f"L{i}"]
    datt_ref = (ref[f"dx1_{i}"] @ P0[p + "wo"].T).astype(np.float32)
    cmp(f"datt_{i}", g.read(tr_dbg["datt"], rows * d), datt_ref)
    cmp(f"dg_{i}", g.read(tr_dbg["dg"], rows * 3 * d), ref[f"dg_{i}"])
    cmp(f"dh2_{i}", g.read(tr_dbg["dh2"], rows * d), ref[f"dh2_{i}"])
    cmp(f"dx1_{i}", g.read(tr_dbg["dx1"], rows * d), ref[f"dx1_{i}"])
    dh1_ref = (ref[f"dqkv_{i}"].reshape(rows, 3 * d) @ P0[p + "wqkv"].T).astype(np.float32)
    cmp(f"dh1_{i}", g.read(tr_dbg["dh1"], rows * d), dh1_ref)
    xx = ref[f"x_in0"] if i == 0 else ref[f"x2_{i-1}"]
    mu = xx.mean(-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1) / np.sqrt(((xx - mu) ** 2).mean(-1, keepdims=True, dtype=np.float32) + np.float32(1e-5))
    dx0_ln_ref = ln_bwd_ref(dh1_ref, xx, P0[p + "ln1g"], mu, inv)[0]
    cmp(f"dx0_ln_{i}", g.read(tr_dbg["dx0_ln"], rows * d), dx0_ln_ref)
