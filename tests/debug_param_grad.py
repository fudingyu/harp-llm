# -*- coding: utf-8 -*-
"""参数级有限差分三方裁决:数值梯度 vs GPU gbuf vs torch autograd。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll import vk_pilot as vp
from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, VkModel, Workspace,
                             VkTinyTrainer, ce_host, torch_reference_grads)

g = GpuKernels(pick_vulkan_adapter().request_device_sync())
data = vp._load_data("out/pilot_v2")
tok = data["tok"]
train_recs = data["train"]
recs = train_recs[:2]
ids, T, ans_pos, tgt_lens = vp.make_batch(tok, recs, ["nl", "json"], 384)
B = len(recs); rows = B * T
d = 128

m = VkModel(g, len(tok.itos), d, 2, 384)
ws = Workspace(g, m, B)
tr = VkTinyTrainer(m, ws, B)
P0 = {nm: m.host_params[nm].copy() for nm in m.names}


def gpu_loss_and_grads():
    logits_buf, acts, xf = tr.forward(ids, T, B, save=True)
    logits_np = g.read(logits_buf, rows * len(tok.itos)).reshape(rows, len(tok.itos))
    loss, dlog = ce_host(logits_np, np.array(ids), ans_pos, tgt_lens, len(tok.itos))
    tr.backward(acts, dlog, rows, T, B)
    grads = {nm: g.read(m.gbuf[nm], m.n(nm)).reshape(m.shapes[m.names.index(nm)])
             for nm in m.names if nm != "emb"}
    # emb
    dx0 = tr.last_dx0
    dEmb = np.zeros_like(m.host_params["emb"])
    np.add.at(dEmb, np.asarray(ids, dtype=np.int64), dx0)
    grads["emb"] = dEmb
    return loss, grads


loss0, grads_gpu = gpu_loss_and_grads()
lg_t, loss_t, grads_t = torch_reference_grads(P0, ids, T, B, ans_pos, tgt_lens,
                                              d, 2, len(tok.itos))

# 数值梯度:采样 10 个参数元素(跨不同张量)
samples = []
rng = np.random.default_rng(9)
for nm in ["emb", "head_w", "L0.wqkv", "L0.ln1g", "L0.bqkv", "L0.wproj",
           "L1.ln2g", "L1.wo", "lnfg"]:
    shape = m.shapes[m.names.index(nm)]
    flat = P0[nm].reshape(-1)
    for _ in range(3):
        samples.append((nm, int(rng.integers(0, flat.size))))

eps = 1e-3
print(f"{'参数':<12} {'数值':>12} {'GPU':>12} {'torch':>12} 判定")
bad = 0
for nm, k in samples:
    shape = m.shapes[m.names.index(nm)]
    flat = m.host_params[nm].reshape(-1)
    buf = m.wbuf[nm]
    flat[k] += eps
    g.dev.queue.write_buffer(buf, 0, np.ascontiguousarray(flat.reshape(shape)))
    lp, _ = gpu_loss_and_grads()
    flat[k] -= 2 * eps
    g.dev.queue.write_buffer(buf, 0, np.ascontiguousarray(flat.reshape(shape)))
    lm, _ = gpu_loss_and_grads()
    flat[k] += eps
    g.dev.queue.write_buffer(buf, 0, np.ascontiguousarray(flat.reshape(shape)))
    num = (lp - lm) / (2 * eps)
    gg = grads_gpu[nm].reshape(-1)[k]
    gt = grads_t[nm].reshape(-1)[k]
    ok = abs(num - gg) < 1e-4 + 0.05 * abs(num)
    bad += 0 if ok else 1
    print(f"{nm:<12} {num:>12.6f} {gg:>12.6f} {gt:>12.6f} {'OK' if ok else 'BAD'}")
print("GPU 不一致:", bad, "/", len(samples))
tr.last_dx0 = None
