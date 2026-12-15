# -*- coding: utf-8 -*-
"""Vulkan GPU 训练 pilot:WGSL 前向+反向+AdamW,宿主(wgpu/Python)编排。

与 harpll/pilot.py(PyTorch-CPU)同任务、同数据、同模型形状,便于对拍与对照。
架构差异声明:pilot.py 的位置编码可学习,本版用冻结正弦位置编码(其余一致)。

对拍(--check):同一份 numpy 权重分别灌进 Vulkan 图与 PyTorch 参考实现,
比较前向 logits 与全部可训练参数的梯度 —— 这是本文件正确性的验收门。

用法:
  python -m harpll.vk_pilot --check
  python -m harpll.vk_pilot --data out/pilot_v2 --out out/pilot_vk --conds B0,B1,B2,B3,C1 --epochs 30
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

import wgpu  # noqa: E402

from . import pilot as cpu_pilot
from .vk_wgsl import WGSL

# ----------------------------------------------------------------------------
# 基础设施(沿用 tiny_transformer.py 的封装,扩展 3D dispatch 与子区读回)
# ----------------------------------------------------------------------------

def cdiv(a, b):
    return (a + b - 1) // b


def ainfo(adapter):
    i = adapter.info
    out = {}
    for k in ("backend_type", "adapter_type", "description"):
        try:
            out[k] = str(i[k])
        except Exception:
            out[k] = str(getattr(i, k, "") or "")
    out["summary"] = str(getattr(adapter, "summary", "") or "")
    return out


def pick_vulkan_adapter():
    enum = getattr(wgpu.gpu, "enumerate_adapters_sync", None)
    adapters = enum() if enum else [wgpu.gpu.request_adapter_sync(power_preference="high-performance")]
    vk = [a for a in adapters if "vulkan" in ainfo(a)["backend_type"].lower()]
    if not vk:
        sys.exit("!! 没找到 Vulkan 后端适配器")
    def rank(a):
        t = (ainfo(a)["adapter_type"] + ainfo(a)["summary"]).lower()
        return 2 if ("cpu" in t or "swift" in t) else 0
    vk.sort(key=rank)
    print(f"[vk] 适配器: {ainfo(vk[0])['summary']}")
    return vk[0]


class GpuKernels:
    def __init__(self, device):
        self.dev = device
        self._pipes = {}
        self._const = {}        # 内联只读参数(形状/超参)的值→buffer 缓存
        self._enc = None        # 批提交:惰性 encoder,read/flush 时统一提交
        self.dispatch_count = 0

    def pipe(self, name):
        if name not in self._pipes:
            try:
                mod = self.dev.create_shader_module(code=WGSL[name])
            except TypeError:
                mod = self.dev.create_shader_module(module=WGSL[name])
            self._pipes[name] = self.dev.create_compute_pipeline(
                layout="auto", compute={"module": mod, "entry_point": "main"})
        return self._pipes[name]

    def buf(self, np_arr=None, nbytes=0, const=False):
        if const and np_arr is not None:
            key = bytes(np_arr)
            if key in self._const:
                return self._const[key]
        n = np_arr.nbytes if np_arr is not None else nbytes
        b = self.dev.create_buffer(
            size=max(n, 4),
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC)
        if np_arr is not None:
            self.dev.queue.write_buffer(b, 0, np.ascontiguousarray(np_arr))
        if const and np_arr is not None:
            self._const[key] = b
        return b

    def flush(self):
        """提交批内挂起的全部 dispatch(WebGPU 同 queue FIFO,write/read 顺序保持)。"""
        if self._enc is not None:
            self.dev.queue.submit([self._enc.finish()])
            self._enc = None

    def run(self, name, buffers, grid):
        p = self.pipe(name)
        bufs = []
        for b in buffers:
            if isinstance(b, np.ndarray):   # 内联形状/超参 → 缓存的只读 buffer
                b = self.buf(b, const=True)
            bufs.append(b)
        bg = self.dev.create_bind_group(
            layout=p.get_bind_group_layout(0),
            entries=[{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                     for i, b in enumerate(bufs)])
        lazy = self._enc is None
        if lazy:                            # 未显式 begin 时惰性开批,read 前自动 flush
            self._enc = self.dev.create_command_encoder()
        cp = self._enc.begin_compute_pass()
        cp.set_pipeline(p)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(grid[0], grid[1] if len(grid) > 1 else 1,
                               grid[2] if len(grid) > 2 else 1)
        cp.end()
        self.dispatch_count += 1

    def read(self, buf, count, offset=0):
        # 该 wgpu 版本的 read_buffer 不支持 offset —— 整读再切片
        self.flush()                        # 先提交挂起 dispatch,否则读到旧数据
        raw = self.dev.queue.read_buffer(buf)
        return np.frombuffer(raw, dtype=np.float32, count=count)


def szbuf(*vals):
    v = list(vals[:4]) + [0] * (4 - len(vals[:4]))
    return np.array(v, dtype=np.uint32)


def szbuf_n(vals):
    return np.array(vals, dtype=np.uint32)


def fbuf(vals):
    return np.array(vals, dtype=np.float32)


def sinusoid_table(max_t, d):
    pos = np.arange(max_t, dtype=np.float32)[:, None]
    i = np.arange(d, dtype=np.float32)[None, :]
    ang = pos / np.power(np.float32(10000.0), (2 * (i // 2)) / np.float32(d))
    pe = np.zeros((max_t, d), np.float32)
    pe[:, 0::2] = np.sin(ang[:, 0::2])
    pe[:, 1::2] = np.cos(ang[:, 1::2])
    return pe


# ----------------------------------------------------------------------------
# 参数仓 + 工作区
# ----------------------------------------------------------------------------

class VkModel:
    """参数(GPU 常驻)+ 梯度 + Adam 状态;emb 的梯度走 host。"""

    def __init__(self, g, V, d, layers, ctx):
        self.g = g
        self.V, self.d, self.L, self.ctx = V, d, layers, ctx
        rng = np.random.default_rng(1234)
        f32 = lambda shape, s=0.02: rng.normal(0, s, shape).astype(np.float32)  # noqa
        self.names, self.shapes = [], []
        P = {"emb": f32((V, d)), "head_w": f32((V, d)),
             "lnfg": np.ones(d, np.float32), "lnfb": np.zeros(d, np.float32)}
        self.names += ["emb", "head_w", "lnfg", "lnfb"]
        self.shapes += [(V, d), (V, d), (d,), (d,)]
        for i in range(layers):
            p = f"L{i}."
            for nm, sh, s in (("ln1g", (d,), None), ("ln1b", (d,), None),
                              ("wqkv", (d, 3 * d), 0.02), ("bqkv", (3 * d,), 0.01),
                              ("wo", (d, d), 0.02), ("bo", (d,), 0.01),
                              ("ln2g", (d,), None), ("ln2b", (d,), None),
                              ("wfc", (d, 3 * d), 0.02), ("bfc", (3 * d,), 0.01),
                              ("wproj", (3 * d, d), 0.02), ("bproj", (d,), 0.01)):
                if s is None:
                    P[p + nm] = (np.ones(d, np.float32) if nm.endswith("g")
                                 else np.zeros(d, np.float32))
                else:
                    P[p + nm] = f32(sh, s)
                self.names.append(p + nm)
                self.shapes.append(sh)
        self.wbuf, self.gbuf, self.mbuf, self.vbuf = {}, {}, {}, {}
        for nm in self.names:
            n = int(np.prod(self.shapes[self.names.index(nm)]))
            self.wbuf[nm] = g.buf(P[nm])
            self.gbuf[nm] = g.buf(nbytes=n * 4)
            # AdamW 一二阶矩必须显式清零 —— wgpu 新建 buffer 内容是未定义内存,
            # 垃圾动量会让训练从第一步就乱飞(这正是 NaN 根因)
            self.mbuf[nm] = g.buf(np.zeros(n, np.float32))
            self.vbuf[nm] = g.buf(np.zeros(n, np.float32))
        self.host_params = {nm: P[nm] for nm in self.names}
        self.host_grads = {nm: np.zeros_like(P[nm]) for nm in self.names}
        self.emb_m = np.zeros_like(P["emb"])
        self.emb_v = np.zeros_like(P["emb"])
        self.pe = sinusoid_table(ctx, d)
        self.pe_buf = g.buf(self.pe.astype(np.float32))
        # clip 的 GPU 归约:全参数平方和 partial(1 次 read);chunk=64 保求和序
        self._sq_chunk = 64
        total_chunks = sum((self.n(nm) + 63) // 64 for nm in self.names)
        self._sq_partial = g.buf(nbytes=max(total_chunks, 1) * 4)

    def n(self, nm):
        return int(np.prod(self.shapes[self.names.index(nm)]))

    def clip_grads(self, max_norm=1.0, host_full=False):
        """梯度范数检测/观测(GPU 归约,1 次 read)。
        语义注:AdamW 的 mh/√vh 对全局梯度缩放不变,scale 对参数更新是数学
        no-op——本函数的实际作用是 NaN 哨兵(partial 非有限即 raise)+范数观测。
        host_full=True:调试模式逐参数读回并同步 host_grads(host-opt 用)。"""
        if host_full:
            return self._clip_grads_host(max_norm)
        total = 0.0
        off = 0
        for nm in self.names:
            n = self.n(nm)
            chunks = (n + self._sq_chunk - 1) // self._sq_chunk
            self.g.run("sqsum", [self.gbuf[nm], self._sq_partial,
                                 szbuf(n, self._sq_chunk, off)], (chunks,))
            off += chunks
        arr = self.g.read(self._sq_partial, off)
        if not np.all(np.isfinite(arr)):
            raise RuntimeError("梯度非有限(GPU sqsum partial)")
        total = float(np.float64(arr[:off].astype(np.float64)).sum())
        norm = float(np.sqrt(total)) + 1e-12
        scale = 1.0 if norm <= max_norm else max_norm / norm
        return scale, None

    def _clip_grads_host(self, max_norm=1.0):
        """旧路径:逐参数读回(26 次 read),仅 host-opt 调试模式使用。"""
        total = 0.0
        cache = {}
        for nm in self.names:
            if nm == "emb":
                continue
            gg = self.g.read(self.gbuf[nm], self.n(nm)).reshape(-1)
            cache[nm] = gg
            total += float((gg.astype(np.float64) ** 2).sum())
        ge = self.host_grads["emb"].reshape(-1).astype(np.float64)
        total += float((ge ** 2).sum())
        norm = float(np.sqrt(total)) + 1e-12
        if not math.isfinite(norm):
            bad = [nm for nm, gg in cache.items()
                   if not np.all(np.isfinite(gg))]
            bad_e = not np.all(np.isfinite(ge))
            raise RuntimeError(
                f"梯度非有限: norm={norm} 坏张量={bad} emb_bad={bad_e}")
        # 同步 host_grads(供 host-AdamW 调试模式使用)
        for nm, gg in cache.items():
            self.host_grads[nm] = gg.reshape(
                self.shapes[self.names.index(nm)]).astype(np.float32)
        if norm <= max_norm:
            return 1.0, cache
        scale = max_norm / norm
        for nm, gg in cache.items():
            if scale != 1.0:
                self.g.dev.queue.write_buffer(
                    self.gbuf[nm], 0,
                    np.ascontiguousarray((gg * np.float32(scale)).reshape(
                        self.shapes[self.names.index(nm)])))
        self.host_grads["emb"] = (ge * scale).astype(np.float32).reshape(
            self.shapes[self.names.index("emb")])
        return scale, cache

    def adamw_gpu(self, step, lr, wd=0.01, b1=0.9, b2=0.999, eps=1e-8):
        # bias correction = 1 - b^t(不是 b^t!);大 step 下 1-b^t → 1,且防下溢
        bc1 = max(1.0 - b1 ** step, 1e-8)
        bc2 = max(1.0 - b2 ** step, 1e-8)
        hp = self.g.buf(fbuf([b1, b2, bc1, bc2, lr, wd, eps]))
        for nm in self.names:
            n = self.n(nm)
            self.g.run("adamw", [self.wbuf[nm], self.gbuf[nm], self.mbuf[nm],
                                 self.vbuf[nm], hp, szbuf(n)], (cdiv(n, 64),))

    def adamw_all_host(self, step, lr, wd=0.01, b1=0.9, b2=0.999, eps=1e-8):
        """调试开关:全部参数用 host numpy AdamW(排除 GPU kernel 嫌疑)。"""
        if not hasattr(self, "host_m"):
            self.host_m = {nm: np.zeros_like(self.host_params[nm]) for nm in self.names}
            self.host_v = {nm: np.zeros_like(self.host_params[nm]) for nm in self.names}
        bc1 = max(1.0 - b1 ** step, 1e-8)
        bc2 = max(1.0 - b2 ** step, 1e-8)
        for nm in self.names:
            g_ = self.host_grads[nm].astype(np.float32)
            self.host_m[nm] = (b1 * self.host_m[nm] + (1 - b1) * g_).astype(np.float32)
            self.host_v[nm] = (b2 * self.host_v[nm] + (1 - b2) * g_ * g_).astype(np.float32)
            mh = self.host_m[nm] / np.float32(bc1)
            vh = self.host_v[nm] / np.float32(bc2)
            upd = lr * (mh / (np.sqrt(vh) + eps) + wd * self.host_params[nm])
            upd = np.clip(upd, -0.01, 0.01)
            self.host_params[nm] = (self.host_params[nm] - upd).astype(np.float32)
            self.g.dev.queue.write_buffer(self.wbuf[nm], 0,
                                          np.ascontiguousarray(self.host_params[nm]))

    def sync_host(self):
        """GPU wbuf → host_params 回读。保存 checkpoint 前必须调用:
        adamw_gpu 直接更新 wbuf,host_params 里的非 emb 参数停在初始值,
        不回读的话存盘的是随机权重(训练成果全部丢失的静默 bug)。"""
        for nm in self.names:
            n = self.n(nm)
            self.host_params[nm] = self.g.read(
                self.wbuf[nm], n).reshape(
                self.shapes[self.names.index(nm)]).astype(np.float32)

    def adamw_emb_host(self, step, lr, wd=0.01, b1=0.9, b2=0.999, eps=1e-8):
        g = self.host_grads["emb"]
        w = self.host_params["emb"]
        self.emb_m = b1 * self.emb_m + (1 - b1) * g
        self.emb_v = b2 * self.emb_v + (1 - b2) * g * g
        bc1 = max(1.0 - b1 ** step, 1e-8)
        bc2 = max(1.0 - b2 ** step, 1e-8)
        mh = self.emb_m / np.float32(bc1)
        vh = self.emb_v / bc2
        upd = lr * (mh / (np.sqrt(vh) + eps) + wd * w)
        w -= np.clip(upd, -0.01, 0.01).astype(np.float32)
        self.g.dev.queue.write_buffer(self.wbuf["emb"], 0, np.ascontiguousarray(w))


class Workspace:
    """按最大尺寸预分配跨步复用缓冲(P/dP/行和/dqkv/logits 及其梯度)。"""

    def __init__(self, g, model, bmax):
        self.g = g
        m = model
        rows = bmax * m.ctx
        # stats1[L] 留给最终 ln_f
        self.stats1 = [g.buf(nbytes=rows * 2 * 4) for _ in range(m.L + 1)]
        self.pmat = [g.buf(nbytes=bmax * 4 * m.ctx * m.ctx * 4) for _ in range(m.L)]
        self.dp = [g.buf(nbytes=bmax * 4 * m.ctx * m.ctx * 4) for _ in range(m.L)]
        self.rowsum = [g.buf(nbytes=bmax * 4 * m.ctx * 4) for _ in range(m.L)]
        self.dqkv = [g.buf(nbytes=rows * 3 * m.d * 4) for _ in range(m.L)]
        self.logits = g.buf(nbytes=rows * m.V * 4)
        self.dlogits = g.buf(nbytes=rows * m.V * 4)
        self.dxf = g.buf(nbytes=rows * m.d * 4)
        self.dx = g.buf(nbytes=rows * m.d * 4)
        # backward 每层临时梯度缓冲预分配(跨层跨步复用;check_finite 调试路径
        # 仍逐层新建以保证 trace 各层独立可查)
        self.bwd_tmp = {
            "dfg": g.buf(nbytes=rows * 3 * m.d * 4),
            "dg": g.buf(nbytes=rows * 3 * m.d * 4),
            "dh2": g.buf(nbytes=rows * m.d * 4),
            "dx1": g.buf(nbytes=rows * m.d * 4),
            "dx1_add": g.buf(nbytes=rows * m.d * 4),
            "datt": g.buf(nbytes=rows * m.d * 4),
            "dh1": g.buf(nbytes=rows * m.d * 4),
            "dx0_ln": g.buf(nbytes=rows * m.d * 4),
            "dx0": g.buf(nbytes=rows * m.d * 4),
            "dx_seed_add": g.buf(nbytes=rows * m.d * 4),  # D3 层种子注入
        }


# ----------------------------------------------------------------------------
# 前向 / 反向 编排
# ----------------------------------------------------------------------------

class VkTinyTrainer:
    def __init__(self, model: VkModel, ws: Workspace, bmax, fwd_monitor=False):
        self.m = model
        self.g = model.g
        self.ws = ws
        self.d, self.L, self.V = model.d, model.L, model.V
        self.bmax = bmax
        self.fwd_monitor = fwd_monitor

    def _lin_fwd(self, act_name, x_buf, wnm, bnm, rows, kin, nout):
        g, w = self.g, self.m
        z = g.buf(nbytes=rows * nout * 4)
        g.run("matmul", [x_buf, w.wbuf[wnm], z, szbuf(rows, kin, nout)],
              (cdiv(nout, 16), cdiv(rows, 16)))
        y = g.buf(nbytes=rows * nout * 4)
        g.run("add", [z, w.wbuf[bnm], y, szbuf(rows * nout, nout)],
              (cdiv(rows * nout, 64),))
        return y, z

    def forward(self, ids_flat, T, B, save=True):
        """ids_flat: [B*T] int32(GPU buffer)。返回 (logits_buf, acts, xf)。
        ⚠️ 共享工作区(stats1/pmat/dqkv...)被每次 forward 覆盖 —— 训练步的顺序
        必须是:先跑所有 no-grad 目标前向,再跑主前向(save=True),立即反传。"""
        g, m, ws = self.g, self.m, self.ws
        d = self.d
        rows = B * T
        acts = {}
        # emb 查表 + 正弦位置编码在 GPU(emb 权重只在 GPU 更新,host 副本 stale)
        ids_arr = np.asarray(ids_flat, dtype=np.uint32)
        if not hasattr(self, "ids_buf") or self.ids_buf.size < rows * 4:
            self.ids_buf = g.buf(ids_arr)
        else:
            g.dev.queue.write_buffer(self.ids_buf, 0, np.ascontiguousarray(ids_arr))
        self.last_ids_buf = self.ids_buf
        x = g.buf(nbytes=rows * d * 4)
        g.run("emb_lookup", [self.ids_buf, m.wbuf["emb"], m.pe_buf, x,
                             szbuf(rows, d, T)], (cdiv(rows * d, 64),))
        if save:
            acts["ids"] = ids_arr.astype(np.int64)
        for i in range(self.L):
            p = f"L{i}."
            y1 = g.buf(nbytes=rows * d * 4)
            stats1 = ws.stats1[i]
            g.run("ln_fwd2", [x, m.wbuf[p + "ln1g"], m.wbuf[p + "ln1b"], y1,
                              stats1, szbuf(rows, d)], (cdiv(rows, 64),))
            qkv_z = g.buf(nbytes=rows * 3 * d * 4)
            g.run("matmul", [y1, m.wbuf[p + "wqkv"], qkv_z, szbuf(rows, d, 3 * d)],
                  (cdiv(3 * d, 16), cdiv(rows, 16)))
            qkv = g.buf(nbytes=rows * 3 * d * 4)
            g.run("add", [qkv_z, m.wbuf[p + "bqkv"], qkv, szbuf(rows * 3 * d, 3 * d)],
                  (cdiv(rows * 3 * d, 64),))
            att = g.buf(nbytes=rows * d * 4)
            # attn_fwd 三拆(并行度 8K→2M;累加/比较序与 v1 一致,逐位;
            # v1 单层实测 50ms@T=247 —— 每 thread 读全 K/V 的 DRAM 流量问题)
            _sz = szbuf_n([T, d, 4, d // 4, B])
            g.run("attn_scores", [qkv, ws.pmat[i], _sz],
                  (cdiv(T, 64), T, B * 4))
            g.run("attn_softmax", [ws.pmat[i], _sz], (cdiv(T, 64), 4, B))
            g.run("attn_out", [ws.pmat[i], qkv, att, _sz],
                  (cdiv(T, 64), d // 4, B * 4))
            o_z = g.buf(nbytes=rows * d * 4)
            g.run("matmul", [att, m.wbuf[p + "wo"], o_z, szbuf(rows, d, d)],
                  (cdiv(d, 16), cdiv(rows, 16)))
            o = g.buf(nbytes=rows * d * 4)
            g.run("add", [o_z, m.wbuf[p + "bo"], o, szbuf(rows * d, d)],
                  (cdiv(rows * d, 64),))
            x1 = g.buf(nbytes=rows * d * 4)
            g.run("add", [x, o, x1, szbuf(rows * d, rows * d)], (cdiv(rows * d, 64),))
            y2 = g.buf(nbytes=rows * d * 4)
            stats2 = g.buf(nbytes=rows * 2 * 4)
            g.run("ln_fwd2", [x1, m.wbuf[p + "ln2g"], m.wbuf[p + "ln2b"], y2,
                              stats2, szbuf(rows, d)], (cdiv(rows, 64),))
            f_z = g.buf(nbytes=rows * 3 * d * 4)
            g.run("matmul", [y2, m.wbuf[p + "wfc"], f_z, szbuf(rows, d, 3 * d)],
                  (cdiv(3 * d, 16), cdiv(rows, 16)))
            f_pre = g.buf(nbytes=rows * 3 * d * 4)
            g.run("add", [f_z, m.wbuf[p + "bfc"], f_pre, szbuf(rows * 3 * d, 3 * d)],
                  (cdiv(rows * 3 * d, 64),))
            fg = g.buf(nbytes=rows * 3 * d * 4)
            g.run("gelu", [f_pre, fg, szbuf(rows * 3 * d)], (cdiv(rows * 3 * d, 64),))
            o2_z = g.buf(nbytes=rows * d * 4)
            g.run("matmul", [fg, m.wbuf[p + "wproj"], o2_z, szbuf(rows, 3 * d, d)],
                  (cdiv(d, 16), cdiv(rows, 16)))
            o2 = g.buf(nbytes=rows * d * 4)
            g.run("add", [o2_z, m.wbuf[p + "bproj"], o2, szbuf(rows * d, d)],
                  (cdiv(rows * d, 64),))
            x2 = g.buf(nbytes=rows * d * 4)
            g.run("add", [x1, o2, x2, szbuf(rows * d, rows * d)], (cdiv(rows * d, 64),))
            if save:
                acts[f"L{i}"] = dict(x_in=x, y1=y1, stats1=stats1, qkv=qkv,
                                     pmat=ws.pmat[i], att=att, x2=x1, y2=y2,
                                     stats2=stats2, f_pre=f_pre, fg=fg)
            x = x2
        if save:
            acts["x_last"] = x
        xf = g.buf(nbytes=rows * d * 4)
        g.run("ln_fwd2", [x, m.wbuf["lnfg"], m.wbuf["lnfb"], xf,
                          ws.stats1[self.L], szbuf(rows, d)], (cdiv(rows, 64),))
        logits = g.buf(nbytes=rows * self.V * 4)
        g.run("matmul_nt", [xf, m.wbuf["head_w"], logits, szbuf(rows, d, self.V)],
              (cdiv(self.V, 16), cdiv(rows, 16)))
        if save:
            acts["xf"] = xf
            cs = getattr(self, "cur_step", -1)
            if self.fwd_monitor and cs > 0 and cs % 50 == 0:
                mon = {"qkv0": float(np.abs(g.read(acts["L0"]["qkv"],
                    rows * 3 * d)).max()),
                    "xf": float(np.abs(g.read(xf, rows * d)).max()),
                    "logits": float(np.abs(g.read(logits, rows * self.V)).max()),
                    "|wqkv|": float(np.linalg.norm(g.read(m.wbuf["L0.wqkv"], d * 3 * d))),
                    "|emb|": float(np.linalg.norm(m.host_params["emb"])),
                    "|head_w|": float(np.linalg.norm(g.read(m.wbuf["head_w"], self.V * d)))}
                print(f"    [fwd] step{cs}: " +
                      " ".join(f"{k}={v:.2e}" for k, v in mon.items()))
        return logits, acts, xf

    def backward(self, acts, dlogits_np, rows, T, B, dh_seed=None, seed_rows=None,
                 batch_info=None, check_finite=False, return_dx=False,
                 layer_seeds=None):
        """dlogits_np: [B*T, V](host,已含 1/掩码数缩放);dh_seed: [B, d] 或 None。
        layer_seeds: {层号 i: [rows? 或 B, d]} —— D3 多层对齐的中间层梯度种子,
        在进入第 i 层反向迭代时加进 dx(该层输出 x2 的梯度),不穿过更高层。
        行语义与 dh_seed 相同:[B, d] 散布到 seed_rows 各行(=ans_pos)。
        返回 dx0 [B*T, d](host)。
        check_finite=True:逐层读回+有限性哨兵+每层独立 buffer(NaN 排查用,
        慢);默认 False:buffer 复用+不读回,训练路径。"""
        g, m, ws = self.g, self.m, self.ws
        d = self.d
        self.trace = {}

        def tmp(name, nbytes):
            return g.buf(nbytes=nbytes) if check_finite else ws.bwd_tmp[name]

        def _lseed_buf(nbytes):
            if not hasattr(self, "lseed_buf") or self.lseed_buf.size < nbytes:
                self.lseed_buf = g.buf(nbytes=nbytes)
            return self.lseed_buf

        def _scatter_seed(seed_bh):
            """[B, d] → [rows, d] 全幅矩阵(ans 行=种子,其余 0)。"""
            full = np.zeros((rows, d), np.float32)
            for b in range(B):
                full[b * T + seed_rows[b]] = seed_bh[b]
            return full.reshape(-1)
        g.dev.queue.write_buffer(ws.dlogits, 0, np.ascontiguousarray(dlogits_np))
        # head_w 梯度 + dxf(ntp 部分)
        g.run("matmul_t", [ws.dlogits, acts["xf"], m.gbuf["head_w"],
                           szbuf(self.V, rows, d)], (cdiv(d, 16), cdiv(self.V, 16)))
        # dxf = dLogits @ head_w(head_w 原样 [V,d] 即 [K=V, N=d] → 普通 matmul;
        # 正向 logits = xf @ head_wᵀ 才是 matmul_nt —— 转置方向不要惯性混用)
        g.run("matmul", [ws.dlogits, m.wbuf["head_w"], ws.dxf, szbuf(rows, self.V, d)],
              (cdiv(d, 16), cdiv(rows, 16)))
        if dh_seed is not None:
            dxf_np = g.read(ws.dxf, rows * d).reshape(rows, d).copy()
            for b in range(B):
                r = b * T + seed_rows[b]
                dxf_np[r] += dh_seed[b]
            g.dev.queue.write_buffer(ws.dxf, 0, np.ascontiguousarray(dxf_np))
        # ln_f 反向
        g.run("ln_bwd_dx", [ws.dxf, acts["x_last"], m.wbuf["lnfg"],
                            ws.stats1[self.L],
                            ws.dx, szbuf(rows, d)], (cdiv(rows, 64),))
        g.run("ln_colsums", [ws.dxf, acts["x_last"],
                             ws.stats1[self.L],
                             m.gbuf["lnfg"], m.gbuf["lnfb"], szbuf(rows, d)],
              (cdiv(d, 64),))
        dx = ws.dx
        if check_finite:
            dx_f = g.read(dx, rows * d)
            if not np.all(np.isfinite(dx_f)):
                raise RuntimeError(
                    f"ln_f bwd 输出非有限: max={np.nanmax(np.abs(dx_f)):.3e}")
        for i in reversed(range(self.L)):
            p = f"L{i}."
            a = acts[f"L{i}"]
            if layer_seeds and i in layer_seeds:
                # D3 注入点:该层输出的对齐梯度种子(进入本层反传前并入 dx)
                seed_buf = _lseed_buf(rows * d * 4)
                g.dev.queue.write_buffer(
                    seed_buf, 0,
                    np.ascontiguousarray(_scatter_seed(layer_seeds[i])))
                dx_s = tmp("dx_seed_add", rows * d * 4)
                g.run("add", [dx, seed_buf, dx_s, szbuf(rows * d, rows * d)],
                      (cdiv(rows * d, 64),))
                dx = dx_s
            # MLP 分支
            g.run("colsum", [dx, m.gbuf[p + "bproj"], szbuf(rows, d)], (cdiv(d, 64),))
            g.run("matmul_t", [a["fg"], dx, m.gbuf[p + "wproj"], szbuf(3 * d, rows, d)],
                  (cdiv(d, 16), cdiv(3 * d, 16)))
            dfg = tmp("dfg", rows * 3 * d * 4)
            g.run("matmul_nt", [dx, m.wbuf[p + "wproj"], dfg, szbuf(rows, d, 3 * d)],
                  (cdiv(3 * d, 16), cdiv(rows, 16)))
            dg = tmp("dg", rows * 3 * d * 4)
            g.run("gelu_bwd", [dfg, a["f_pre"], dg, szbuf(rows * 3 * d)],
                  (cdiv(rows * 3 * d, 64),))
            g.run("colsum", [dg, m.gbuf[p + "bfc"], szbuf(rows, 3 * d)], (cdiv(3 * d, 64),))
            g.run("matmul_t", [a["y2"], dg, m.gbuf[p + "wfc"], szbuf(d, rows, 3 * d)],
                  (cdiv(3 * d, 16), cdiv(d, 16)))
            dh2 = tmp("dh2", rows * d * 4)
            g.run("matmul_nt", [dg, m.wbuf[p + "wfc"], dh2, szbuf(rows, 3 * d, d)],
                  (cdiv(d, 16), cdiv(rows, 16)))
            # ln2 反向 → d(x1);注意残差:dx1 = dx(恒等) + dh2 经 ln
            dx1 = tmp("dx1", rows * d * 4)
            g.run("ln_bwd_dx", [dh2, a["x2"], m.wbuf[p + "ln2g"], a["stats2"],
                                dx1, szbuf(rows, d)], (cdiv(rows, 64),))
            g.run("ln_colsums", [dh2, a["x2"], a["stats2"], m.gbuf[p + "ln2g"],
                                 m.gbuf[p + "ln2b"], szbuf(rows, d)], (cdiv(d, 64),))
            dx1_add = tmp("dx1_add", rows * d * 4)
            g.run("add", [dx, dx1, dx1_add, szbuf(rows * d, rows * d)],
                  (cdiv(rows * d, 64),))
            dx1 = dx1_add
            # attention 分支
            g.run("colsum", [dx1, m.gbuf[p + "bo"], szbuf(rows, d)], (cdiv(d, 64),))
            g.run("matmul_t", [a["att"], dx1, m.gbuf[p + "wo"], szbuf(d, rows, d)],
                  (cdiv(d, 16), cdiv(d, 16)))
            datt = tmp("datt", rows * d * 4)
            g.run("matmul_nt", [dx1, m.wbuf[p + "wo"], datt, szbuf(rows, d, d)],
                  (cdiv(d, 16), cdiv(rows, 16)))
            # attn_dp_bmm:batched tiled [T,hd]@[hd,T]ᵀ(bh 升 grid.z),单元素累加序与 v1 相同;
            # rowsum 由 attn_dp_rowsum 补(原 attn_dp 一并产出)
            g.run("attn_dp_bmm", [datt, a["qkv"], ws.dp[i],
                                  szbuf_n([T, d, 4, d // 4, B])],
                  (cdiv(T, 16), cdiv(T, 16), B * 4))
            g.run("attn_dp_rowsum", [a["pmat"], ws.dp[i], ws.rowsum[i],
                                     szbuf_n([T, d, 4, d // 4, B])], (cdiv(T, 64), 4, B))
            # v2:并行度改造版(j 通道升 grid.y,数值与 v1 逐位一致;见 vk_wgsl 注释)
            g.run("attn_dv2", [a["pmat"], datt, ws.dqkv[i], szbuf_n([T, d, 4, d // 4, B])],
                  (cdiv(T, 64), d // 4, B * 4))
            g.run("attn_dq2", [a["pmat"], ws.dp[i], ws.rowsum[i], a["qkv"], ws.dqkv[i],
                               szbuf_n([T, d, 4, d // 4, B])], (cdiv(T, 64), d // 4, B * 4))
            g.run("attn_dk2", [a["pmat"], ws.dp[i], ws.rowsum[i], a["qkv"], ws.dqkv[i],
                               szbuf_n([T, d, 4, d // 4, B])], (cdiv(T, 64), d // 4, B * 4))
            g.run("colsum", [ws.dqkv[i], m.gbuf[p + "bqkv"], szbuf(rows, 3 * d)],
                  (cdiv(3 * d, 64),))
            g.run("matmul_t", [a["y1"], ws.dqkv[i], m.gbuf[p + "wqkv"],
                               szbuf(d, rows, 3 * d)], (cdiv(3 * d, 16), cdiv(d, 16)))
            dh1 = tmp("dh1", rows * d * 4)
            g.run("matmul_nt", [ws.dqkv[i], m.wbuf[p + "wqkv"], dh1, szbuf(rows, 3 * d, d)],
                  (cdiv(d, 16), cdiv(rows, 16)))
            dx0_ln = tmp("dx0_ln", rows * d * 4)
            g.run("ln_bwd_dx", [dh1, a["x_in"], m.wbuf[p + "ln1g"], a["stats1"],
                                dx0_ln, szbuf(rows, d)], (cdiv(rows, 64),))
            g.run("ln_colsums", [dh1, a["x_in"], a["stats1"], m.gbuf[p + "ln1g"],
                                 m.gbuf[p + "ln1b"], szbuf(rows, d)], (cdiv(d, 64),))
            dx0 = tmp("dx0", rows * d * 4)
            g.run("add", [dx1, dx0_ln, dx0, szbuf(rows * d, rows * d)],
                  (cdiv(rows * d, 64),))
            dx = dx0
            if check_finite:
                dx_f = g.read(dx, rows * d)
                if not np.all(np.isfinite(dx_f)):
                    if batch_info:
                        print(f"  炸点 batch: {batch_info}")
                    raise RuntimeError(
                        f"backward 层{i} dx0 非有限: "
                        f"max={np.nanmax(np.abs(dx_f)):.3e}")
            self.trace[f"L{i}"] = dict(dfg=dfg, dg=dg, dh2=dh2, dx1=dx1,
                                       datt=datt, dqkv=ws.dqkv[i], dh1=dh1,
                                       dx0_ln=dx0_ln, dx0=dx0, dx_in=dx)
        self.last_dx_buf = dx   # dEmb 的 GPU 端 matmul_t 直接接此 buffer
        if return_dx or check_finite:
            self.last_dx0 = g.read(dx, rows * d).reshape(rows, d).copy()
            return self.last_dx0
        self.last_dx0 = None
        return None


# ----------------------------------------------------------------------------
# numpy 侧:CE、JEPA、预测器
# ----------------------------------------------------------------------------

def ce_host(logits_np, ids, ans_pos, tgt_lens, V):
    """返回 (loss, dlogits)。logits_np [B*T, V],ids [B*T]。"""
    B = len(ans_pos)
    T = len(ids) // B
    dlog = np.zeros_like(logits_np)
    total = sum(tgt_lens)
    loss = 0.0
    for b in range(B):
        ap = ans_pos[b]
        for i in range(tgt_lens[b]):
            t = ap + 1 + i
            lg = logits_np[b * T + t - 1]
            mx = lg.max()
            e = np.exp(lg - mx)
            pr = e / e.sum()
            tid = ids[b * T + t]
            loss += -np.log(max(pr[tid], 1e-12))
            drow = pr.copy()
            drow[tid] -= 1.0
            dlog[b * T + t - 1] = drow
    loss /= max(total, 1)
    dlog /= max(total, 1)
    return float(loss), dlog


def jepa_loss_grad(h, tgt):
    """norm-MSE(h, tgt) 及对 h 的梯度(目标端 stop-grad)。h/tgt [B, d]。"""
    size = h.size
    na = np.linalg.norm(h, axis=1, keepdims=True) + 1e-12
    nt = np.linalg.norm(tgt, axis=1, keepdims=True) + 1e-12
    ah = h / na
    bh = tgt / nt
    diff = ah - bh
    loss = float(np.mean(diff * diff))
    dah = 2.0 * diff / size
    dh = (dah - (dah * ah).sum(axis=1, keepdims=True) * ah) / na
    return loss, dh.astype(np.float32)


class NPred:
    """numpy 两层 MLP 预测器(d→d→d, GELU)。"""

    def __init__(self, d, rng):
        s = 0.02
        self.W1 = rng.normal(0, s, (d, d)).astype(np.float32)
        self.b1 = np.zeros(d, np.float32)
        self.W2 = rng.normal(0, s, (d, d)).astype(np.float32)
        self.b2 = np.zeros(d, np.float32)
        self.m = [np.zeros_like(self.W1), np.zeros_like(self.b1),
                  np.zeros_like(self.W2), np.zeros_like(self.b2)]
        self.v = [np.zeros_like(self.W1), np.zeros_like(self.b1),
                  np.zeros_like(self.W2), np.zeros_like(self.b2)]

    def forward(self, h):
        self.h_in = h
        u = h @ self.W1 + self.b1
        c = np.float32(np.sqrt(2.0 / np.pi))
        self.u = u
        self.g = (0.5 * u * (1.0 + np.tanh(c * (u + np.float32(0.044715) * u * u * u)))).astype(np.float32)
        return self.g @ self.W2 + self.b2

    def backward(self, dz):
        dW2 = self.g.T @ dz
        db2 = dz.sum(axis=0)
        dg = dz @ self.W2.T
        c = np.float32(np.sqrt(2.0 / np.pi))
        t = np.tanh(c * (self.u + np.float32(0.044715) * self.u * self.u * self.u))
        du = dg * (0.5 * (1 + t) + 0.5 * self.u * (1 - t * t) * c *
                   (1 + 3 * np.float32(0.044715) * self.u * self.u)).astype(np.float32)
        dW1 = self.h_in.T @ du
        db1 = du.sum(axis=0)
        dh = du @ self.W1.T
        return dh.astype(np.float32), [dW1.astype(np.float32), db1.astype(np.float32),
                                       dW2.astype(np.float32), db2.astype(np.float32)]

    def adamw(self, grads, step, lr, b1=0.9, b2=0.999, wd=0.01, eps=1e-8):
        params = [self.W1, self.b1, self.W2, self.b2]
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            mh = self.m[i] / max(1.0 - b1 ** step, 1e-8)
            vh = self.v[i] / max(1.0 - b2 ** step, 1e-8)
            p -= lr * (mh / (np.sqrt(vh) + eps) + wd * p)


# ----------------------------------------------------------------------------
# 批构造
# ----------------------------------------------------------------------------

def make_batch(tok, recs, views, ctx):
    """recs 与 views 等长;返回 (ids_flat list, T, ans_pos list, tgt_lens list)。"""
    built = [cpu_pilot.build_seq(tok, r, v, True, ctx) for r, v in zip(recs, views)]
    T = max(len(b[0]) for b in built)
    ids = []
    for b in built:
        ids += b[0] + [0] * (T - len(b[0]))          # PAD=0
    ans_pos = [min(b[1], T - 1) for b in built]
    tgt_lens = [b[2] for b in built]
    return ids, T, ans_pos, tgt_lens


def make_nobatch(tok, recs, views, ctx):
    """无答案序列(配对目标/层 sheet)。返回 (ids_flat, T, repr_pos list)。"""
    built = [cpu_pilot.build_seq(tok, r, v, False, ctx) for r, v in zip(recs, views)]
    T = max(len(b[0]) for b in built)
    ids = []
    pos = []
    for b in built:
        ids += b[0] + [0] * (T - len(b[0]))
        pos.append(min(b[1], T - 1))
    return ids, T, pos


def make_sheet_batch(tok, recs, ctx, level):
    """单一层级的 sheet 批(B 条)—— 工作区按 batch 大小预分配,禁止 3B 混批。"""
    built = [cpu_pilot.build_sheet_seq(tok, r, level, ctx) for r in recs]
    T = max(len(b) for b in built)
    ids = []
    pos = []
    for b in built:
        ids += b + [0] * (T - len(b))
        pos.append(len(b) - 1)
    return ids, T, pos


def repr_rows(g, xf_buf, rows_pos, T, B, d):
    """从 xf [B*T, d] 读回指定 (b, 行内位置) 的行。"""
    flat = g.read(xf_buf, B * T * d).reshape(B, T, d)
    return np.array([flat[b, p] for b, p in enumerate(rows_pos)], dtype=np.float32)


# ----------------------------------------------------------------------------
# PyTorch 对拍参考(冻结正弦位置编码,其余与 pilot.py TinyLM 同构)
# ----------------------------------------------------------------------------

def torch_reference_grads(P, ids_flat, T, B, ans_pos, tgt_lens, d, layers, V):
    import torch
    torch.manual_seed(0)
    f32 = lambda nm: torch.tensor(P[nm], dtype=torch.float32)  # noqa
    wt = {nm: f32(nm) for nm in P}
    for nm in wt:
        wt[nm].requires_grad_(nm != "__pe__")
    pe = torch.tensor(sinusoid_table(T, d), dtype=torch.float32)
    ids_t = torch.tensor(ids_flat, dtype=torch.long).reshape(B, T)

    x = wt["emb"][ids_t] + pe[None, :T, :]
    for i in range(layers):
        p = f"L{i}."
        h = F_layernorm(x, wt[p + "ln1g"], wt[p + "ln1b"])
        qkv = h @ wt[p + "wqkv"] + wt[p + "bqkv"]
        B_, T_, _ = qkv.shape
        hd = d // 4
        q = qkv[..., :d].reshape(B_, T_, 4, hd).permute(0, 2, 1, 3)
        k = qkv[..., d:2 * d].reshape(B_, T_, 4, hd).permute(0, 2, 1, 3)
        v = qkv[..., 2 * d:].reshape(B_, T_, 4, hd).permute(0, 2, 1, 3)
        s = (q @ k.transpose(-2, -1)) / float(hd ** 0.5)
        mask = torch.triu(torch.ones(T_, T_, dtype=torch.bool), 1)
        s = s.masked_fill(mask[None, None], float("-inf"))
        wgt = torch.softmax(s, dim=-1)
        att = (wgt @ v).permute(0, 2, 1, 3).reshape(B_, T_, d)
        o = att @ wt[p + "wo"] + wt[p + "bo"]
        x = x + o
        h = F_layernorm(x, wt[p + "ln2g"], wt[p + "ln2b"])
        f_pre = h @ wt[p + "wfc"] + wt[p + "bfc"]
        fg = torch.nn.functional.gelu(f_pre, approximate="tanh")
        x = x + fg @ wt[p + "wproj"] + wt[p + "bproj"]
    xf = F_layernorm(x, wt["lnfg"], wt["lnfb"])
    logits = xf @ wt["head_w"].T

    # 掩码 CE(与 ce_host 同口径:mean over masked positions)
    tgt_ids, mask_rows = [], []
    for b in range(B):
        ap = ans_pos[b]
        for i in range(tgt_lens[b]):
            t = ap + 1 + i
            tgt_ids.append(ids_flat[b * T + t])
            mask_rows.append(b * T + t - 1)
    tgt = torch.tensor(tgt_ids, dtype=torch.long)
    rowsel = torch.tensor(mask_rows, dtype=torch.long)
    sel = logits.reshape(-1, V)[rowsel]
    loss = torch.nn.functional.cross_entropy(sel, tgt)
    loss.backward()
    return logits.detach().numpy(), loss.item(), \
        {nm: (wt[nm].grad.numpy() if wt[nm].grad is not None else None)
         for nm in wt if nm != "__pe__"}


def F_layernorm(x, g, b):
    import torch
    return torch.nn.functional.layer_norm(
        x, (x.shape[-1],), weight=g, bias=b, eps=1e-5)


def run_check(d=128, layers=2, ctx=384):
    """Vulkan vs PyTorch:前向 logits + 全参数梯度对拍。"""
    import torch
    adapter = pick_vulkan_adapter()
    g = GpuKernels(adapter.request_device_sync())
    tok_recs = _load_data("out/pilot_v2")
    tok = tok_recs["tok"]
    recs = tok_recs["train"][:2]
    views = ["nl", "json"]
    ids, T, ans_pos, tgt_lens = make_batch(tok, recs, views, ctx)
    B = len(recs)
    rows = B * T

    m = VkModel(g, len(tok.itos), d, layers, ctx)
    P = {nm: m.host_params[nm].copy() for nm in m.names}

    tr = VkTinyTrainer(m, Workspace(g, m, B), B)
    logits_buf, acts, xf = tr.forward(ids, T, B, save=True)
    logits_gpu = g.read(logits_buf, rows * len(tok.itos)).reshape(rows, len(tok.itos))

    loss_np, dlog = ce_host(logits_gpu, np.array(ids), ans_pos, tgt_lens,
                            len(tok.itos))
    g.dev.queue.write_buffer(tr.ws.dlogits, 0, np.ascontiguousarray(dlog))
    tr.backward(acts, dlog, rows, T, B)

    gpu_grads = {nm: (g.read(m.gbuf[nm], m.n(nm)).reshape(m.shapes[m.names.index(nm)])
                      if nm != "emb" else None) for nm in m.names if nm != "emb"}

    print(f"[check] Vulkan 前向/反向完成,rows={rows}, T={T}")
    print(f"[check] host CE loss = {loss_np:.6f}")

    lg_t, loss_t, grads_t = torch_reference_grads(P, ids, T, B, ans_pos,
                                                  tgt_lens, d, layers,
                                                  len(tok.itos))
    lg_t = lg_t.reshape(-1, len(tok.itos))
    dl = float(np.abs(logits_gpu - lg_t).max())
    # dxf 中间对拍(ln_f 的输入梯度)
    dxf_gpu = g.read(tr.ws.dxf, rows * d).reshape(rows, d)
    import torch as _t
    w2 = _t.tensor(P["head_w"])
    dl2 = _t.tensor(dlog).reshape(rows, -1)
    dxf_t = (dl2 @ w2).numpy()
    print(f"[check] dxf max|Δ| = {np.abs(dxf_gpu - dxf_t).max():.3e}")
    print(f"[check] logits max|Δ| = {dl:.3e} (torch loss={loss_t:.6f}) "
          f"→ {'PASS' if dl < 5e-3 else 'FAIL'}")
    worst = []
    for nm, gt in grads_t.items():
        if gt is None or nm == "emb":
            continue
        gg = gpu_grads[nm]
        denom = np.abs(gt).max() + 1e-8
        rel = float(np.abs(gg - gt).max() / denom)
        worst.append((rel, nm, denom))
    worst.sort(reverse=True)
    for rel, nm, denom in worst[:6]:
        print(f"    grad {nm:<14} rel_maxΔ = {rel:.3e}  (|g|max={denom:.3e})")
    ok = dl < 5e-3 and worst[0][0] < 5e-2
    print(f"[check] 梯度对拍 {'PASS ✓' if ok else 'FAIL ✗'}(最差 {worst[0][0]:.3e} @ {worst[0][1]})")
    return ok


def _load_data(data_dir):
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    tok = cpu_pilot.CharTok.build(recs)
    return {"tok": tok, "train": [r for r in recs if r["split_role"] == "train"],
            "all": recs}


def collapse_stats_np(repr_mat: np.ndarray) -> dict:
    h = repr_mat / (np.linalg.norm(repr_mat, axis=1, keepdims=True) + 1e-12)
    cos = h @ h.T
    off = cos[~np.eye(cos.shape[0], dtype=bool)]
    return {"repr_std": round(float(repr_mat.std(axis=0).mean()), 4),
            "pair_cos": round(float(off.mean()), 4)}


VIEWS = ["nl", "json", "math", "code"]


# ----------------------------------------------------------------------------
# 训练一个条件
# ----------------------------------------------------------------------------

def train_cond(cond, train_recs, tok, cfg, g):
    rng = random.Random(cfg.seed)
    nprng = np.random.default_rng(cfg.seed)
    m = VkModel(g, len(tok.itos), cfg.d, cfg.layers, cfg.ctx)
    ws = Workspace(g, m, cfg.batch)
    tr = VkTinyTrainer(m, ws, cfg.batch)
    preds = {"B1": 1, "C1": 1, "B2": 1, "B3": 3}.get(cond)
    preds = [NPred(cfg.d, nprng) for _ in range(preds or 0)]

    log, collapse = [], {}
    step = 0
    t0 = time.time()
    for ep in range(cfg.epochs):
        order = list(range(len(train_recs)))
        rng.shuffle(order)
        for i in range(0, len(order), cfg.batch):
            recs = [train_recs[k] for k in order[i:i + cfg.batch]]
            views = [rng.choice(VIEWS) for _ in recs]
            jloss = 0.0
            dh_seed = None
            step += 1

            # 1) 先算 no-grad 目标前向(避免覆盖主前向的工作区)
            if cond in ("B1", "C1"):
                if cond == "B1":
                    pair_recs = recs
                    pair_views = [rng.choice([v2 for v2 in VIEWS if v2 != v])
                                  for v in views]
                else:
                    pair_views = [rng.choice(VIEWS) for _ in recs]
                    pair_recs = [rng.choice(
                        [x for x in train_recs
                         if x["family"] == r["family"]
                         and x["sample_id"] != r["sample_id"]] or [r])
                        for r in recs]
                pids, pT, ppos = make_nobatch(tok, pair_recs, pair_views, cfg.ctx)
                _, _, pxf = tr.forward(pids, pT, len(recs), save=False)
                repr_j = repr_rows(g, pxf, ppos, pT, len(recs), cfg.d)
            elif cond in ("B2", "B3"):
                tgts = []
                for lv in ("Z1", "Z2", "Z3"):
                    sids, sT, spos = make_sheet_batch(tok, recs, cfg.ctx, lv)
                    _, _, sxf = tr.forward(sids, sT, len(recs), save=False)
                    tgts.append(repr_rows(g, sxf, spos, sT, len(recs), cfg.d))

            # 2) 主前向(save=True)
            ids, T, ans_pos, tgt_lens = make_batch(tok, recs, views, cfg.ctx)
            B = len(recs)
            rows = B * T
            tr.cur_step = step
            logits_buf, acts, xf = tr.forward(ids, T, B, save=True)
            logits_np = g.read(logits_buf, rows * len(tok.itos)).reshape(
                rows, len(tok.itos))
            loss_ntp, dlog = ce_host(logits_np, np.array(ids), ans_pos,
                                     tgt_lens, len(tok.itos))
            # repr 冻结表征:JEPA 条件每步要,B0/C2 每 50 步一次坍塌观测(read 预算)
            need_repr = cond not in ("B0", "C2") or step % 50 == 1
            repr_i = repr_rows(g, xf, ans_pos, T, B, cfg.d) if need_repr else None

            # 3) JEPA(纯 host)
            if cond in ("B1", "C1"):
                z = preds[0].forward(repr_i)
                jloss, dz = jepa_loss_grad(z, repr_j)
                dh_i, pgrads = preds[0].backward(dz)
                preds[0].adamw(pgrads, step, cfg.lr)
                dh_seed = cfg.lam * dh_i
                collapse = collapse_stats_np(repr_i) if repr_i is not None else {}
            elif cond in ("B2", "B3"):
                total = 0.0
                dh_acc = np.zeros_like(repr_i)
                if cond == "B2":
                    z = preds[0].forward(repr_i)
                    dz_acc = np.zeros_like(z)
                    for k in range(3):
                        jl, dzk = jepa_loss_grad(z, tgts[k])
                        total += jl
                        dz_acc += dzk
                    jloss = total / 3
                    dh_i, pgrads = preds[0].backward(dz_acc / 3)
                    preds[0].adamw(pgrads, step, cfg.lr)
                else:
                    for k in range(3):
                        z = preds[k].forward(repr_i)
                        jl, dzk = jepa_loss_grad(z, tgts[k])
                        total += jl
                        dhi, pg = preds[k].backward(dzk)
                        preds[k].adamw(pg, step, cfg.lr)
                        dh_acc += dhi
                    jloss = total / 3
                dh_seed = cfg.lam * dh_acc
                collapse = collapse_stats_np(repr_i) if repr_i is not None else {}

            loss_total = loss_ntp + cfg.lam * jloss
            if getattr(cfg, "max_steps", 0) and step >= cfg.max_steps:
                print(f"  [{cond}] max_steps {cfg.max_steps} 达到,存检查点")
                m.sync_host()
                ck = {nm: m.host_params[nm] for nm in m.names}
                np.savez(os.path.join(cfg.out, f"{cond}_vk.npz"), **ck,
                         **{f"pred{k}_{j}": v for k, pr in enumerate(preds)
                            for j, v in enumerate([pr.W1, pr.b1, pr.W2, pr.b2])})
                return {"ckpt": os.path.join(cfg.out, f"{cond}_vk.npz"),
                        "log_tail": log[-50:], "collapse": collapse,
                        "steps": step, "train_sec": round(time.time() - t0, 1)}
            # NaN 哨兵:定位第一现场
            if not math.isfinite(loss_total):
                lg_nan = int(np.sum(~np.isfinite(logits_np)))
                dxf_nan = int(np.sum(~np.isfinite(
                    g.read(ws.dxf, rows * cfg.d))))
                dqkv_nan = int(np.sum(~np.isfinite(
                    g.read(ws.dqkv[0], rows * 3 * cfg.d))))
                raise RuntimeError(
                    f"NaN@step{step} cond={cond}: loss_ntp={loss_ntp} "
                    f"logits_nan={lg_nan} dxf_nan={dxf_nan} "
                    f"dqkv_L0_nan={dqkv_nan}")
            # 4) 反传(主前向的激活仍在工作区)
            dx0 = tr.backward(acts, dlog, rows, T, B,
                              dh_seed=dh_seed, seed_rows=ans_pos,
                              batch_info=[(r["sample_id"], r["template_id"]) for r in recs])
            # dEmb 全 GPU:onehot(ids)ᵀ @ dx0(row 升序累加,与 np.add.at 逐位一致);
            # dx0 的有限性哨兵由 clip 的 sqsum partial 覆盖
            if not hasattr(tr, "oh_buf") or tr.oh_buf.size < rows * len(tok.itos):
                tr.oh_buf = g.buf(nbytes=rows * len(tok.itos) * 4)
            g.run("onehot", [tr.last_ids_buf, tr.oh_buf,
                             szbuf(rows, len(tok.itos))],
                  (cdiv(rows * len(tok.itos), 64),))
            g.run("matmul_t", [tr.oh_buf, tr.last_dx_buf, m.gbuf["emb"],
                               szbuf(len(tok.itos), rows, cfg.d)],
                  (cdiv(cfg.d, 16), cdiv(len(tok.itos), 16)))
            # 5) 梯度裁剪(GPU 归约) + 优化器(warmup:前 100 步线性升温)
            m.clip_grads(1.0, host_full=getattr(cfg, "host_opt", False))
            lr_now = cfg.lr * min(1.0, step / 100.0)
            if getattr(cfg, "host_opt", False):
                # host-opt 调试模式:emb 梯度需读回(host 全参数 AdamW)
                dx0 = tr.last_dx0 if tr.last_dx0 is not None else g.read(
                    tr.last_dx_buf, rows * cfg.d).reshape(rows, cfg.d)
                dEmb = np.zeros_like(m.host_params["emb"])
                np.add.at(dEmb, np.asarray(ids, dtype=np.int64), dx0)
                m.host_grads["emb"] = dEmb
                m.adamw_all_host(step, lr_now)
            else:
                m.adamw_gpu(step, lr_now)
            log.append({"step": step, "loss": round(loss_total, 4),
                        "ntp": round(loss_ntp, 4), "jepa": round(jloss, 4)})
        if (ep + 1) % 5 == 0 or ep == cfg.epochs - 1:
            tail = log[-20:]
            print(f"  [{cond}] ep{ep + 1}/{cfg.epochs} "
                  f"loss={np.mean([x['loss'] for x in tail]):.3f} "
                  f"ntp={np.mean([x['ntp'] for x in tail]):.3f} "
                  f"jepa={np.mean([x['jepa'] for x in tail]):.4f} "
                  f"({time.time() - t0:.0f}s)")

    # 保存前必须把 GPU 训练后的权重回读到 host(见 sync_host 注释)
    m.sync_host()
    ck = {nm: m.host_params[nm] for nm in m.names}
    ck_path = os.path.join(cfg.out, f"{cond}_vk.npz")
    np.savez(ck_path, **ck, **{f"pred{k}_{j}": v for k, pr in enumerate(preds)
                               for j, v in enumerate(
                                   [pr.W1, pr.b1, pr.W2, pr.b2])})
    return {"ckpt": ck_path, "log_tail": log[-50:], "collapse": collapse,
            "steps": step, "train_sec": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------
# 评测(贪心解码 → 解析 → oracle 判定;B=1 无梯度前向)
# ----------------------------------------------------------------------------

def load_vk_model(g, ck_path, tok, cfg):
    z = np.load(ck_path)
    m = VkModel(g, len(tok.itos), cfg.d, cfg.layers, cfg.ctx)
    for nm in m.names:
        m.host_params[nm] = z[nm].astype(np.float32)
        g.dev.queue.write_buffer(m.wbuf[nm], 0,
                                 np.ascontiguousarray(m.host_params[nm]))
    return m


def eval_cond(m, ws, tr, eval_splits, tok, cfg, g):
    out = {}
    feats = {}
    d = cfg.d
    for split, recs in eval_splits.items():
        per_fam = {}
        n_ok = 0
        H = []
        for r in recs:
            built = cpu_pilot.build_seq(tok, r, "nl", False, cfg.ctx - 40)
            ids = list(built[0])
            repr_pos = min(built[1], len(ids) - 1)
            gen = []
            for _ in range(40):
                cur = ids + gen
                while len(cur) > cfg.ctx:
                    cur = [cur[0]] + cur[1:]
                lg, _, xf = tr.forward(np.array(cur, dtype=np.int32),
                                       len(cur), 1, save=False)
                row = g.read(lg, len(cur) * len(tok.itos)).reshape(
                    len(cur), len(tok.itos))[-1]
                nxt = int(np.argmax(row))
                gen.append(nxt)
                if nxt == cpu_pilot.EOS:
                    break
            xf_rows = repr_rows(g, xf, [repr_pos], len(cur), 1, d)
            H.append(xf_rows[0])
            text = tok.decode(gen)
            cand = cpu_pilot.parse_answer(r["family"], text)
            ok = cpu_pilot.verify_answer(r, cand)
            pf = per_fam.setdefault(r["family"], {"n": 0, "ok": 0})
            pf["n"] += 1
            pf["ok"] += int(ok)
            n_ok += int(ok)
        out[split] = {"n": len(recs),
                      "success": round(n_ok / max(len(recs), 1), 3),
                      "per_family": {k: round(v["ok"] / v["n"], 3)
                                     for k, v in per_fam.items()}}
        feats[split] = np.array(H)
    return out, feats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--out", default="out/pilot_vk")
    ap.add_argument("--conds", default="B0,B1,B2,B3,C1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--host-opt", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--seed", type=int, default=20261113)
    cfg = ap.parse_args(argv)
    os.makedirs(cfg.out, exist_ok=True)

    if cfg.check:
        ok = run_check(d=cfg.d, layers=cfg.layers, ctx=cfg.ctx)
        sys.exit(0 if ok else 1)

    adapter = pick_vulkan_adapter()
    g = GpuKernels(adapter.request_device_sync())
    data = _load_data(cfg.data)
    tok = data["tok"]
    train_recs = data["train"]
    eval_splits = {}
    for sp in ("iid_val", "iid_test", "ood_comp", "ood_len", "ood_style",
               "ood_domain", "counterfactual"):
        pool = [r for r in data["all"] if r["split_role"] == sp]
        if pool:
            eval_splits[sp] = pool
    fam_train = {}
    for r in train_recs:
        fam_train.setdefault(r["family"], []).append(r)
    eval_splits["train_sample"] = [r for fam in ("T1", "T2", "T4")
                                   for r in fam_train[fam][:10]]
    print(f"[vk] 数据: train {len(train_recs)} | 词表 {len(tok.itos)}")

    report = {"cfg": vars(cfg), "backend": "vulkan-wgpu", "conds": {}}
    for cond in cfg.conds.split(","):
        info = train_cond(cond, train_recs, tok, cfg, g)
        m = load_vk_model(g, info["ckpt"], tok, cfg)
        ws = Workspace(g, m, 1)
        tr = VkTinyTrainer(m, ws, 1)
        ev, feats = eval_cond(m, ws, tr, eval_splits, tok, cfg, g)
        info["eval"] = ev
        info["probe"] = cpu_pilot.probe(feats, eval_splits, seed=cfg.seed)
        report["conds"][cond] = info
        print(f"[{cond}] eval:", json.dumps(ev, ensure_ascii=False))
        print(f"[{cond}] probe:", json.dumps(info["probe"], ensure_ascii=False))
        print(f"[{cond}] collapse:", json.dumps(info["collapse"], ensure_ascii=False))

    with open(os.path.join(cfg.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("report →", os.path.join(cfg.out, "report.json"))


if __name__ == "__main__":
    main()
