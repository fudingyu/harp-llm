# -*- coding: utf-8 -*-
"""满负荷 T=247 确认: attn_fwd 的 T² 放大 + 整步 GPU 纯执行。"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")
import numpy as np, wgpu
from harpll import vk_pilot as vp
from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, VkModel,
                             Workspace, VkTinyTrainer, ce_host, cdiv, szbuf, szbuf_n)
from harpll import vk_eval

D, L, CTX, B = 256, 4, 384, 8
dev = pick_vulkan_adapter().request_device_sync()
g = GpuKernels(dev)
sent = dev.create_buffer(size=4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
wait = lambda: dev.queue.read_buffer(sent)
data = vk_eval._load("out/pilot_v2"); tok = data["tok"]; V = len(tok.itos)
m = VkModel(g, V, D, L, CTX); ws = Workspace(g, m, B); tr = VkTinyTrainer(m, ws, B)
ids0, T0, ap0, tl0 = vp.make_batch(tok, data["train"][:B], ["nl"] * B, CTX)

def repad(T):
    ids = []
    for b in range(B):
        seq = ids0[b * T0:(b + 1) * T0]
        ids += list(seq) + [0] * (T - T0)
    return ids, T, ap0, tl0

def attn_fwd_time(T, n=8):
    rows = B * T
    qkv = g.buf(np.zeros((rows, 3 * D), np.float32))
    att = g.buf(nbytes=rows * D * 4)
    sz = g.buf(szbuf_n([T, D, 4, D // 4, B]), const=True)
    p = g.pipe("attn_fwd"); ts = []
    for _ in range(n):
        enc = dev.create_command_encoder(); cp = enc.begin_compute_pass()
        bg = dev.create_bind_group(layout=p.get_bind_group_layout(0),
            entries=[{"binding": i, "resource": {"buffer": bb, "offset": 0, "size": bb.size}}
                     for i, bb in enumerate([qkv, att, ws.pmat[0], sz])])
        cp.set_pipeline(p); cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(cdiv(T, 64), 4, B); cp.end()
        t = time.perf_counter(); dev.queue.submit([enc.finish()]); wait()
        ts.append(time.perf_counter() - t)
    ts.sort(); return ts[len(ts)//2] * 1000

print("attn_fwd 单kernel(含fence) T 缩放:")
for T in (171, 247, 384):
    print(f"  T={T:3d}: {attn_fwd_time(T):6.1f} ms  (grid={cdiv(T,64)}x4x8)")

# 整步 GPU 纯执行 @ T=247 (fake-read 批提交)
ids, T, ap, tl = repad(247); rows = B * T
g.read = lambda buf, count, offset=0: np.zeros(count, np.float32)
def step():
    lb, acts, xf = tr.forward(ids, T, B, save=True)
    lg = g.read(lb, rows * V).reshape(rows, V)
    loss, dlog = ce_host(lg, np.array(ids), ap, tl, V)
    tr.backward(acts, dlog, rows, T, B)
    if not hasattr(tr, "oh_buf"): tr.oh_buf = g.buf(nbytes=rows * V * 4)
    g.run("onehot", [tr.last_ids_buf, tr.oh_buf, szbuf(rows, V)], (cdiv(rows * V, 64),))
    g.run("matmul_t", [tr.oh_buf, tr.last_dx_buf, m.gbuf["emb"], szbuf(V, rows, D)],
          (cdiv(D, 16), cdiv(V, 16)))
    m.clip_grads(1.0); m.adamw_gpu(1, 1e-4)
    g.flush(); t = time.perf_counter(); wait(); return time.perf_counter() - t
step()
ts = sorted(step() for _ in range(5))
print(f"\n满负荷 T=247 整步 GPU 纯执行(fake-read批): med={ts[2]*1000:.0f} ms "
      f"(文档标定 409ms/步)")
print(f"attn_fwd×4层 占比估算: {attn_fwd_time(247)*4:.0f} ms")