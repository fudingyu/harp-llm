# -*- coding: utf-8 -*-
"""matmul 变体 kernel 级最小对拍。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll.vk_pilot import GpuKernels, pick_vulkan_adapter, szbuf, szbuf_n, cdiv

g = GpuKernels(pick_vulkan_adapter().request_device_sync())
rng = np.random.default_rng(7)

M, K, N = 9, 16, 7
A = rng.normal(0, 1, (M, K)).astype(np.float32)
B = rng.normal(0, 1, (N, K)).astype(np.float32)   # matmul_nt 的 B 存 [N,K]
B2 = rng.normal(0, 1, (K, N)).astype(np.float32)  # matmul_t 的 B 存 [K,N]
ab, bb, b2b = g.buf(A), g.buf(B), g.buf(B2)

# matmul_nt: C[M,N] = A @ Bᵀ
c = g.buf(nbytes=M * N * 4)
g.run("matmul_nt", [ab, bb, c, szbuf(M, K, N)], (cdiv(N, 8), cdiv(M, 8)))
got = g.read(c, M * N).reshape(M, N)
ref = A @ B.T
print("matmul_nt max|Δ| =", np.abs(got - ref).max())

# matmul_t: C[M,N] = Aᵀ @ B2, A 存 [K,M] —— 用 Aᵀ 的存储视角
At = np.ascontiguousarray(A.T)  # [K, M]
atb = g.buf(At)
c2 = g.buf(nbytes=M * N * 4)
g.run("matmul_t", [atb, b2b, c2, szbuf(M, K, N)], (cdiv(N, 8), cdiv(M, 8)))
got2 = g.read(c2, M * N).reshape(M, N)
ref2 = At.T @ B2  # = A @ B2
print("matmul_t max|Δ| =", np.abs(got2 - ref2).max())
