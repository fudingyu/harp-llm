# -*- coding: utf-8 -*-
"""d256/l4 形状冒烟:1 步前向+反向+AdamW 全链有限性检查(正式矩阵前 30 秒保险)。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll import vk_pilot as vp
from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, VkModel, Workspace,
                             VkTinyTrainer, ce_host, NPred)

D, L, CTX = 256, 4, 384
g = GpuKernels(pick_vulkan_adapter().request_device_sync())
data = vp._load_data("out/pilot_v2")
tok = data["tok"]
recs = data["train"][:2]
ids, T, ans_pos, tgt_lens = vp.make_batch(tok, recs, ["nl", "json"], CTX)
B = len(recs)
rows = B * T

m = VkModel(g, len(tok.itos), D, L, CTX)
ws = Workspace(g, m, B)
tr = VkTinyTrainer(m, ws, B)

logits_buf, acts, xf = tr.forward(ids, T, B, save=True)
logits_np = g.read(logits_buf, rows * len(tok.itos)).reshape(rows, len(tok.itos))
assert np.isfinite(logits_np).all(), "logits 有非有限值"
loss, dlog = ce_host(logits_np, np.array(ids), ans_pos, tgt_lens, len(tok.itos))
assert np.isfinite(loss), f"loss 非有限: {loss}"
dx0 = tr.backward(acts, dlog, rows, T, B)
assert np.isfinite(dx0).all(), "dx0 有非有限值"

m.clip_grads(1.0)
m.adamw_gpu(1, 1e-4)
m.adamw_emb_host(1, 1e-4)

# JEPA 预测头在 d256 下的 shape(冻结表征取自 <ans> 位,与训练路径一致)
rng = np.random.default_rng(0)
xf_rows = vp.repr_rows(g, xf, ans_pos, T, B, D)
p = NPred(D, rng)
z = p.forward(xf_rows)
assert z.shape == (B, D), f"NPred 输出 shape 异常: {z.shape}"

print(f"SMOKE PASS  d={D} L={L} vocab={len(tok.itos)} loss={loss:.4f} "
      f"参数量={sum(m.n(nm) for nm in m.names)/1e6:.2f}M")
