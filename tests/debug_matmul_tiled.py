# -*- coding: utf-8 -*-
"""tiled matmul 三变体专项对拍:覆盖 M/K/N 非 16 倍数边界。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll.vk_pilot import GpuKernels, pick_vulkan_adapter, szbuf

g = GpuKernels(pick_vulkan_adapter().request_device_sync())
rng = np.random.default_rng(7)

# (M, K, N) 覆盖:16 倍数、M 非整除、K 非整除、N 非整除(vocab 275)、小矩阵
cases = [(1976, 256, 768), (1976, 256, 275), (37, 17, 33), (64, 256, 768),
         (256, 33, 64), (1, 1, 1), (33, 49, 65)]

def ref_mm(A, B):
    return A.astype(np.float64) @ B.astype(np.float64)

bad = 0
for (M, K, N) in cases:
    A = rng.normal(0, 1, (M, K)).astype(np.float32)
    Bn = rng.normal(0, 1, (N, K)).astype(np.float32)   # nt: [N,K]
    Bt = rng.normal(0, 1, (K, N)).astype(np.float32)   # t/normal: [K,N]

    Ab, Bnb, Btb = g.buf(A), g.buf(Bn), g.buf(Bt)
    Cb = g.buf(nbytes=M * N * 4)

    # normal: A[M,K] @ B[K,N]
    g.run("matmul", [Ab, Btb, Cb, szbuf(M, K, N)], ((N + 15) // 16, (M + 15) // 16))
    got = g.read(Cb, M * N).reshape(M, N)
    ref = ref_mm(A, Bt)
    d1 = np.abs(got - ref).max()
    ok1 = d1 < 1e-3 * max(1.0, np.abs(ref).max()) * K / 16

    # nt: A[M,K] @ Bᵀ (B 存 [N,K])
    g.run("matmul_nt", [Ab, Bnb, Cb, szbuf(M, K, N)], ((N + 15) // 16, (M + 15) // 16))
    got = g.read(Cb, M * N).reshape(M, N)
    ref = ref_mm(A, Bn.T)
    d2 = np.abs(got - ref).max()
    ok2 = d2 < 1e-3 * max(1.0, np.abs(ref).max()) * K / 16

    # t: Aᵀ[M,K] @ B[K,N] (A 存 [K,M])
    At = np.ascontiguousarray(A.T)
    g.run("matmul_t", [Ab if False else g.buf(At), Btb, Cb, szbuf(M, K, N)],
          ((N + 15) // 16, (M + 15) // 16))
    got = g.read(Cb, M * N).reshape(M, N)
    ref = ref_mm(At.T, Bt)
    d3 = np.abs(got - ref).max()
    ok3 = d3 < 1e-3 * max(1.0, np.abs(ref).max()) * K / 16

    status = "".join(("OK " if o else "BAD") for o in (ok1, ok2, ok3))
    bad += sum(1 for o in (ok1, ok2, ok3) if not o)
    print(f"M={M:5d} K={K:3d} N={N:4d}  Δ={d1:.2e}/{d2:.2e}/{d3:.2e}  {status}")

print("BAD 项:", bad)
