# -*- coding: utf-8 -*-
"""matmul kernel microbenchmark:朴素(备份版) vs tiled,真实训练形状。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

import harpll.vk_wgsl as cur_wgsl
from harpll.vk_pilot import GpuKernels, pick_vulkan_adapter, szbuf

g = GpuKernels(pick_vulkan_adapter().request_device_sync())

# 朴素版(优化前备份)作为对照 kernel 名:pmat_naive 等
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_preopt_pkg"))
naive_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "_preopt_backup", "vk_wgsl.py"), encoding="utf-8").read()
ns = {}
exec(compile(naive_src, "naive_wgsl", "exec"), ns)
NAIVE = ns["WGSL"]

cur_wgsl.WGSL["matmul_naive"] = NAIVE["matmul"]

rng = np.random.default_rng(3)
M, K, N = 1976, 256, 768
A = rng.normal(0, 1, (M, K)).astype(np.float32)
B = rng.normal(0, 1, (K, N)).astype(np.float32)
Ab, Bb = g.buf(A), g.buf(B)
Cb = g.buf(nbytes=M * N * 4)

def bench(name, grid):
    g.run(name, [Ab, Bb, Cb, szbuf(M, K, N)], grid)   # 预热/编译
    g.flush()
    t0 = time.perf_counter()
    R = 20
    for _ in range(R):
        g.run(name, [Ab, Bb, Cb, szbuf(M, K, N)], grid)
    g.flush()
    return (time.perf_counter() - t0) / R * 1000

t_naive = bench("matmul_naive", ((N + 7) // 8, (M + 7) // 8))
t_tile = bench("matmul", ((N + 15) // 16, (M + 15) // 16))
ref = A.astype(np.float64) @ B.astype(np.float64)
got = g.read(Cb, M * N).reshape(M, N)
print(f"naive(8x8, 每thread全K直读): {t_naive:7.2f} ms")
print(f"tiled(16x16, 共享内存):      {t_tile:7.2f} ms   正确性 max|Δ|={np.abs(got-ref).max():.2e}")
print(f"加速比: {t_naive/t_tile:.2f}x")
