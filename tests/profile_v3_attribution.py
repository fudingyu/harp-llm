# -*- coding: utf-8 -*-
"""v3 满负荷 409ms 归因探针(不改生产代码, monkeypatch 注入)。

原理:
- real 模式: 正常一步, 分段计时(read 段 = GPU 等待 + fence 往返)
- fake 模式: g.read 返回零数组不触发 flush → 全步 130 dispatch 进一个 encoder,
  末尾 on_submitted_work_done_sync 一次性等 GPU → 段时 = 纯 CPU 录制,
  末尾等待 = GPU 纯执行 + 一次 fence。两模式相减即归因。
- fence-only: 空队列 submit + on_submitted_work_done_sync / 小 read 的分布
- pass 粒度 A/B: 26 个独立 adamw dispatch, 26 pass vs 1 pass 26 dispatch
- attn_fwd 单 kernel GPU 时间(真实 grid, 未做 v2 并行度改造的前向)
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

import numpy as np
import wgpu

from harpll import vk_pilot as vp
from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, VkModel,
                             Workspace, VkTinyTrainer, ce_host, cdiv, szbuf,
                             szbuf_n)
from harpll import vk_eval

D, L, CTX = 256, 4, 384
B = 8


def stats(xs):
    xs = sorted(xs)
    n = len(xs)
    return (f"med={xs[n//2]*1000:7.1f} min={xs[0]*1000:7.1f} "
            f"max={xs[-1]*1000:7.1f} mean={sum(xs)/n*1000:7.1f} ms")


def make_waiter(dev):
    # wgpu-py 0.32 的 on_submitted_work_done_sync 有回调签名 bug,
    # 用 4B 哨兵 read 作 GPU 完成同步点(= copy+fence+map, 与生产 read 同路径)
    sentinel = dev.create_buffer(size=4,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    def wait():
        dev.queue.read_buffer(sentinel)
    return wait


def fence_probe(dev, tag, n=15):
    lat_done, lat_read = [], []
    wait = make_waiter(dev)
    buf = dev.create_buffer(size=1024,
                            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    for i in range(n):
        t = time.perf_counter()
        dev.queue.submit([])
        wait()
        lat_done.append(time.perf_counter() - t)
        t = time.perf_counter()
        dev.queue.read_buffer(buf)
        lat_read.append(time.perf_counter() - t)
        time.sleep(0.02)
    print(f"[{tag}] 空submit+4B哨兵read: {stats(lat_done)}")
    print(f"[{tag}] 1KB read_buffer   : {stats(lat_read)}")


def main():
    adapter = pick_vulkan_adapter()
    dev = adapter.request_device_sync()
    g = GpuKernels(dev)
    data = vk_eval._load("out/pilot_v2")
    tok = data["tok"]
    train = data["train"][:B]
    m = VkModel(g, len(tok.itos), D, L, CTX)
    ws = Workspace(g, m, B)
    tr = VkTinyTrainer(m, ws, B)
    V = len(tok.itos)
    ids, T, ans_pos, tgt_lens = vp.make_batch(tok, train, ["nl"] * B, CTX)
    rows = B * T
    wait = make_waiter(dev)
    print(f"[shape] B={B} T={T} rows={rows} V={V} "
          f"(满负荷参照 T=247; 本批 logits={rows*V*4/1e6:.1f}MB)")

    # ---- CPU 录制成本插桩 ----
    rec_time = [0.0]
    orig_run = g.run

    def timed_run(name, buffers, grid):
        t = time.perf_counter()
        orig_run(name, buffers, grid)
        rec_time[0] += time.perf_counter() - t

    g.run = timed_run

    def one_step(fake):
        t = {}
        rec_time[0] = 0.0
        if fake:
            g.read = lambda buf, count, offset=0: np.zeros(count, np.float32)
        else:
            g.read = GpuKernels.read.__get__(g)
        c = time.perf_counter()
        logits_buf, acts, xf = tr.forward(ids, T, B, save=True)
        t["fwd(录制)"] = time.perf_counter() - c
        c = time.perf_counter()
        logits_np = g.read(logits_buf, rows * V).reshape(rows, V)
        t["read_logits"] = time.perf_counter() - c
        c = time.perf_counter()
        loss, dlog = ce_host(logits_np, np.array(ids), ans_pos, tgt_lens, V)
        t["ce_host"] = time.perf_counter() - c
        c = time.perf_counter()
        tr.backward(acts, dlog, rows, T, B)
        t["bwd(录制)"] = time.perf_counter() - c
        c = time.perf_counter()
        g.run("onehot", [tr.last_ids_buf, tr.oh_buf if hasattr(tr, "oh_buf")
                         else g.buf(nbytes=rows * V * 4), szbuf(rows, V)],
              (cdiv(rows * V, 64),))
        if not hasattr(tr, "oh_buf"):
            tr.oh_buf = g.buf(nbytes=rows * V * 4)
        g.run("matmul_t", [tr.oh_buf, tr.last_dx_buf, m.gbuf["emb"],
                           szbuf(V, rows, D)], (cdiv(D, 16), cdiv(V, 16)))
        m.clip_grads(1.0)
        t["clip(sqsum+read)"] = time.perf_counter() - c
        c = time.perf_counter()
        m.adamw_gpu(1, 1e-4)
        t["adamw(录制)"] = time.perf_counter() - c
        c = time.perf_counter()
        g.flush()
        wait()
        t["末尾GPU等待"] = time.perf_counter() - c
        t["CPU录制合计"] = rec_time[0]
        return t

    for fake in (False, True):
        one_step(fake)  # warm
        agg, totals = {}, []
        for _ in range(5):
            tt = one_step(fake)
            totals.append(sum(v for k, v in tt.items() if k != "CPU录制合计"))
            for k, v in tt.items():
                agg[k] = agg.get(k, 0.0) + v
        tag = "fake-read(全GPU批)" if fake else "real(正常训练步)"
        print(f"\n[{tag}] 5 步平均, 总 {sum(totals)/5*1000:.0f} ms/步")
        for k, v in sorted(agg.items(), key=lambda x: -x[1]):
            print(f"  {k:18s} {v/5*1000:7.1f} ms")

    # ---- pass 粒度 A/B: 26 个独立 adamw ----
    hp = g.buf(vp.fbuf([0.9, 0.999, 0.1, 0.001, 1e-4, 0.01, 1e-8]))
    jobs = [(m.wbuf[nm], m.gbuf[nm], m.mbuf[nm], m.vbuf[nm], hp,
             g.buf(szbuf(m.n(nm)), const=True)) for nm in m.names]
    grids = [(cdiv(m.n(nm), 64),) for nm in m.names]

    def bench_passes(merged, n=10):
        ts = []
        for _ in range(n):
            enc = dev.create_command_encoder()
            if merged:
                cp = enc.begin_compute_pass()
            for (bufs, grid) in zip(jobs, grids):
                if not merged:
                    cp = enc.begin_compute_pass()
                p = g.pipe("adamw")
                bg = dev.create_bind_group(
                    layout=p.get_bind_group_layout(0),
                    entries=[{"binding": i, "resource": {"buffer": b, "offset": 0,
                                                         "size": b.size}}
                             for i, b in enumerate(bufs)])
                cp.set_pipeline(p)
                cp.set_bind_group(0, bg)
                cp.dispatch_workgroups(*grid)
                if not merged:
                    cp.end()
            if merged:
                cp.end()
            t = time.perf_counter()
            dev.queue.submit([enc.finish()])
            wait()
            ts.append(time.perf_counter() - t)
        return ts

    bench_passes(False, 3)
    a = bench_passes(False)
    b = bench_passes(True)
    print(f"\n[pass粒度] adamw×26 独立dispatch: 26pass {stats(a)} | 1pass {stats(b)}")

    # ---- attn_fwd 单 kernel GPU 时间(真实 grid) ----
    qkv = g.buf(np.zeros((rows, 3 * D), np.float32))
    att = g.buf(nbytes=rows * D * 4)
    ts = []
    for _ in range(10):
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        p = g.pipe("attn_fwd")
        bufs = [qkv, att, ws.pmat[0], g.buf(szbuf_n([T, D, 4, D // 4, B]), const=True)]
        bg = dev.create_bind_group(
            layout=p.get_bind_group_layout(0),
            entries=[{"binding": i, "resource": {"buffer": bb, "offset": 0,
                                                 "size": bb.size}}
                     for i, bb in enumerate(bufs)])
        cp.set_pipeline(p)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(cdiv(T, 64), 4, B)
        cp.end()
        t = time.perf_counter()
        dev.queue.submit([enc.finish()])
        wait()
        ts.append(time.perf_counter() - t)
    print(f"[attn_fwd] 单kernel×10(含fence): {stats(ts)}")

    # ---- buffer 分配 churn ----
    t = time.perf_counter()
    for _ in range(200):
        bb = dev.create_buffer(size=rows * 3 * D * 4,
                               usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
        bb.destroy()
    print(f"[buffer churn] create+destroy 200次(2MB): "
          f"{(time.perf_counter()-t)/200*1000:.3f} ms/次")

    # ---- 逐 kernel GPU 时间排名(每 kernel 后 flush+4B哨兵read) ----
    per_kernel = {}
    orig_run2 = g.run

    def sync_run(name, buffers, grid):
        t = time.perf_counter()
        orig_run2(name, buffers, grid)
        g.flush()
        wait()
        per_kernel[name] = per_kernel.get(name, 0.0) + (time.perf_counter() - t)

    g.read = GpuKernels.read.__get__(g)
    g.run = sync_run
    one_step(False)  # warm(含逐kernel同步)
    per_kernel.clear()
    t_all = time.perf_counter()
    one_step(False)
    wall = time.perf_counter() - t_all
    g.run = timed_run
    print(f"\n[逐kernel排名] 整步 {wall*1000:.0f} ms (每kernel含一次fence)")
    for nm, v in sorted(per_kernel.items(), key=lambda x: -x[1])[:14]:
        print(f"  {nm:18s} {v*1000:7.1f} ms")

    # ---- fence 分布: Vulkan vs DX12 ----
    print()
    fence_probe(dev, "Vulkan")
    for a2 in wgpu.gpu.enumerate_adapters_sync():
        if a2.info["backend_type"] == "D3D12" and a2.info["adapter_type"] != "CPU":
            dev2 = a2.request_device_sync()
            fence_probe(dev2, "DX12")
            break


if __name__ == "__main__":
    main()