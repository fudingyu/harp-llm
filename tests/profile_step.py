# -*- coding: utf-8 -*-
"""每步耗时构成 profile:定位 Vulkan 训练的瓶颈(dispatch overhead vs 真算力)。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll import vk_pilot as vp
from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, VkModel,
                             Workspace, VkTinyTrainer, ce_host)
from harpll import vk_eval

D, L, CTX = 256, 4, 384
g = GpuKernels(pick_vulkan_adapter().request_device_sync())
data = vk_eval._load("out/pilot_v2")
tok = data["tok"]
train = data["train"][:8]

m = VkModel(g, len(tok.itos), D, L, CTX)
ws = Workspace(g, m, 8)
tr = VkTinyTrainer(m, ws, 8)
B, V = 8, len(tok.itos)

ids, T, ans_pos, tgt_lens = vp.make_batch(tok, train, ["nl"] * B, CTX)
rows = B * T

def one_step(warm=False):
    t = {}
    c = time.perf_counter()
    logits_buf, acts, xf = tr.forward(ids, T, B, save=True)
    g.dev.queue.submit([])
    t["fwd"] = time.perf_counter() - c
    c = time.perf_counter()
    logits_np = g.read(logits_buf, rows * V).reshape(rows, V)
    t["read_logits"] = time.perf_counter() - c
    c = time.perf_counter()
    loss, dlog = ce_host(logits_np, np.array(ids), ans_pos, tgt_lens, V)
    t["ce_host"] = time.perf_counter() - c
    c = time.perf_counter()
    tr.backward(acts, dlog, rows, T, B)
    g.dev.queue.submit([])
    t["bwd"] = time.perf_counter() - c
    c = time.perf_counter()
    m.clip_grads(1.0)
    t["clip(读回26buf)"] = time.perf_counter() - c
    c = time.perf_counter()
    m.adamw_gpu(1, 1e-4)
    g.dev.queue.submit([])
    t["adamw_gpu"] = time.perf_counter() - c
    c = time.perf_counter()
    m.adamw_emb_host(1, 1e-4)
    t["adamw_emb"] = time.perf_counter() - c
    return t

one_step(warm=True)  # 预热
N = 10
agg = {}
for _ in range(N):
    for k, v in one_step().items():
        agg[k] = agg.get(k, 0.0) + v
total = sum(agg.values())
print(f"{N} 步平均耗时分解 (总 {total/N*1000:.0f} ms/步):")
for k, v in sorted(agg.items(), key=lambda x: -x[1]):
    print(f"  {k:18s} {v/N*1000:7.1f} ms  ({v/total*100:4.1f}%)")
