# -*- coding: utf-8 -*-
"""10 步 loss 基线:优化前后必须逐位一致(确定性 harness,与 run_one 同初始化序)。"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll import vk_pilot as vp
from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, VkModel,
                             Workspace, VkTinyTrainer, ce_host, szbuf, cdiv)
from harpll import vk_eval

SEED = 20261113
D, LAYERS, CTX, BATCH, LR = 256, 4, 384, 8, 1e-4

g = GpuKernels(pick_vulkan_adapter().request_device_sync())
data = vk_eval._load("out/pilot_v2")
tok = data["tok"]
train_recs = data["train"]

m = VkModel(g, len(tok.itos), D, LAYERS, CTX)
ws = Workspace(g, m, BATCH)
tr = VkTinyTrainer(m, ws, BATCH)

rng = random.Random(SEED)
nprng = np.random.default_rng(SEED)

losses = []
step = 0
order = list(range(len(train_recs)))
rng.shuffle(order)
for i in range(0, len(order), BATCH):
    recs_b = [train_recs[k] for k in order[i:i + BATCH]]
    views = [rng.choice(vp.VIEWS) for _ in recs_b]
    ids, T, ans_pos, tgt_lens = vp.make_batch(tok, recs_b, views, CTX)
    B = len(recs_b)
    rows = B * T
    step += 1
    logits_buf, acts, xf = tr.forward(ids, T, B, save=True)
    logits_np = g.read(logits_buf, rows * len(tok.itos)).reshape(rows, len(tok.itos))
    loss, dlog = ce_host(logits_np, np.array(ids), ans_pos, tgt_lens, len(tok.itos))
    tr.backward(acts, dlog, rows, T, B)
    # dEmb 全 GPU(与 run_one 新路径一致)
    if not hasattr(tr, "oh_buf") or tr.oh_buf.size < rows * len(tok.itos):
        tr.oh_buf = g.buf(nbytes=rows * len(tok.itos) * 4)
    g.run("onehot", [tr.last_ids_buf, tr.oh_buf,
                     szbuf(rows, len(tok.itos))], (cdiv(rows * len(tok.itos), 64),))
    g.run("matmul_t", [tr.oh_buf, tr.last_dx_buf, m.gbuf["emb"],
                       szbuf(len(tok.itos), rows, D)],
          (cdiv(D, 16), cdiv(len(tok.itos), 16)))
    m.clip_grads(1.0)
    lr_now = LR * min(1.0, step / 100.0)
    m.adamw_gpu(step, lr_now)
    losses.append({"step": step, "loss": round(loss, 6)})
    if step >= 10:
        break

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_10steps.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(losses, f, indent=2)
print(json.dumps(losses, indent=2))
print(f"→ {out}")
