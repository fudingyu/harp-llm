# -*- coding: utf-8 -*-
"""teacher forcing 诊断(对齐与训练 ce_host 严格一致):
源=logits[ap .. ap+n-1],目标=ids[ap+1 .. ap+n](完整答案含 EOS)。
用法: python -I tests/diag_tf.py [ckpt] [d] [layers]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll import vk_pilot as vp
from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, VkModel,
                             Workspace, VkTinyTrainer)
from harpll import vk_eval

CKPT = sys.argv[1] if len(sys.argv) > 1 else \
    "out/matrix_v1/seed20261113/B0/B0_vk.npz"
D = int(sys.argv[2]) if len(sys.argv) > 2 else 256
L = int(sys.argv[3]) if len(sys.argv) > 3 else 4
CTX = 384

g = GpuKernels(pick_vulkan_adapter().request_device_sync())
data = vk_eval._load("out/pilot_v2")
tok = data["tok"]
train = data["train"]

z = np.load(CKPT)
m = VkModel(g, len(tok.itos), D, L, CTX)
for nm in m.names:
    if nm in z:
        m.host_params[nm] = z[nm].astype(np.float32)
        g.dev.queue.write_buffer(m.wbuf[nm], 0,
                                 np.ascontiguousarray(m.host_params[nm]))
ws = Workspace(g, m, 4)
tr = VkTinyTrainer(m, ws, 4)
V = len(tok.itos)

batch = train[:8]
views = ["nl"] * len(batch)
ids, T, ans_pos, tgt_lens = vp.make_batch(tok, batch, views, CTX)
B = len(batch)
rows = B * T
lg, _, _ = tr.forward(ids, T, B, save=False)
logits = g.read(lg, rows * V).reshape(rows, V)
mx = logits.max(axis=1, keepdims=True)
logp = logits - (mx + np.log(np.exp(logits - mx).sum(axis=1, keepdims=True)))

hit = tot = 0
nll_sum = 0.0
for b, rec in enumerate(batch):
    ap = ans_pos[b]
    n = tgt_lens[b]                      # 答案+EOS 长度
    tgt = np.array(ids[b * T + ap + 1: b * T + ap + 1 + n])
    sel = np.arange(b * T + ap, b * T + ap + n)
    sub = logp[sel]
    pred = sub.argmax(axis=1)
    pt = sub[np.arange(n), tgt]
    h = int((pred == tgt).sum())
    hit += h
    tot += n
    nll_sum += float(-pt.mean()) * n
    print(f"[{rec['family']}] n={n} hit={h}/{n} NLL/char={-pt.mean():.3f}")
    print(f"  gold   : {tok.decode(list(tgt))!r}")
    print(f"  tf-pred: {tok.decode(list(pred))!r}")

print(f"\nTF 答案字符命中率(含 EOS): {hit}/{tot} = {hit / tot:.3f}   "
      f"平均NLL/char: {nll_sum / tot:.3f}")
