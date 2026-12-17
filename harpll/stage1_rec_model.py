# -*- coding: utf-8 -*-
"""Stage 1 (S1-REC) ~10.6M 纯全注意力双向递归 Transformer 骨架。

设计要点（docs/PREREG-STAGE1-15M-REC-2026-12-17.md §3）：
- 纯 PyTorch 实现，零 transformers / BPE / HF 权重依赖；
- 全序列 609 tokens 显式关闭因果掩码 (`is_causal=False`)，允许终点 `G` 向起点 `S` 双向回传信息；
- 三段式骨架：Entry(2层) → Core(2层权重共享, 循环 K 圈) → Exit(2层) → 末位 <ACT> 4 动作头；
- 跨圈共享可学习逐维门控 `loop_gate` (初值 0.5) + 固定正弦步嵌入 `e_k`，
  严格保证 K ∈ {1, 2, 4, 8, ...} 时总参数量与可训练参数量逐个完全一致。
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll.stage1_grid import SEQ_LEN, VOCAB_SIZE


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = SEQ_LEN, theta: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim 必须为偶数: {head_dim}")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = q.shape[-2]
        cos = self.cos_cached[:, :, :t, :].to(dtype=q.dtype, device=q.device)
        sin = self.sin_cached[:, :, :t, :].to(dtype=q.dtype, device=q.device)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class BiDirAttention(nn.Module):
    """标准多头双向自注意力（显式 is_causal=False）。"""

    def __init__(self, d_model: int, n_heads: int, rope: RotaryEmbedding):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} 不能被 n_heads={n_heads} 整除")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope = rope
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, d))


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_heads: int, rope: RotaryEmbedding):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = BiDirAttention(d_model, n_heads, rope)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


def sinusoidal_loop_embed(step_idx: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """无额外可学习参数的固定正弦圈数嵌入，区分第 1..K 圈迭代。

    base=32（而非 10000）：K≤8 时相邻圈夹角足够大（base=10000 时 cos(e0,e1)=0.973，
    模型几乎分不清第 1 圈与第 2 圈）。
    """
    half = dim // 2
    inv = torch.exp(-math.log(32.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1))
    ang = float(step_idx + 1) * inv
    emb = torch.cat((ang.sin(), ang.cos()), dim=-1)
    if emb.numel() < dim:
        emb = F.pad(emb, (0, dim - emb.numel()))
    return emb.to(dtype).view(1, 1, dim)


class Stage1RecTransformer(nn.Module):
    """Entry(2) → Core(2, K 圈双向循环) → Exit(2) → 末位 <ACT> 4 动作头。"""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 384,
        d_ff: int = 1024,
        n_heads: int = 6,
        k_loops: int = 4,
        n_entry: int = 2,
        n_core: int = 2,
        n_exit: int = 2,
        gate_init: float = 0.5,
        max_seq_len: int = SEQ_LEN,
    ):
        super().__init__()
        if k_loops < 1:
            raise ValueError(f"k_loops 必须 >= 1: {k_loops}")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.k_loops = int(k_loops)
        self.max_seq_len = max_seq_len

        self.embed = nn.Embedding(vocab_size, d_model)
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)
        self.entry_layers = nn.ModuleList([
            TransformerBlock(d_model, d_ff, n_heads, self.rope) for _ in range(n_entry)
        ])
        self.core_layers = nn.ModuleList([
            TransformerBlock(d_model, d_ff, n_heads, self.rope) for _ in range(n_core)
        ])
        self.exit_layers = nn.ModuleList([
            TransformerBlock(d_model, d_ff, n_heads, self.rope) for _ in range(n_exit)
        ])
        self.core_norm = RMSNorm(d_model)
        self.loop_gate = nn.Parameter(torch.full((d_model,), float(gate_init)))
        self.final_norm = RMSNorm(d_model)
        self.act_head = nn.Linear(d_model, 4)

        self.apply(self._init_weights)
        # 确保 loop_gate 在全局 apply 后仍保持指定初值
        with torch.no_grad():
            self.loop_gate.fill_(float(gate_init))

    @staticmethod
    def _init_weights(mod: nn.Module) -> None:
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def gate_stats(self) -> dict:
        g = torch.tanh(self.loop_gate.detach().float())
        return {
            "raw_abs_mean": round(float(self.loop_gate.detach().float().abs().mean()), 4),
            "tanh_abs_mean": round(float(g.abs().mean()), 4),
            "tanh_mean": round(float(g.mean()), 4),
            "tanh_min": round(float(g.min()), 4),
            "tanh_max": round(float(g.max()), 4),
        }

    def forward_features(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed(ids)
        for blk in self.entry_layers:
            x = blk(x)
        x0 = x
        h = x0
        g = torch.tanh(self.loop_gate).to(dtype=h.dtype).view(1, 1, -1)
        # 按总圈数缩放更新（零新增参数）：g 跨圈共享，若不缩放则残差范数随 K 线性膨胀
        # （实测 K=8 进 Exit 层时范数 79.0 vs K=1 的 11.5），会污染 K 的单变量对比。
        # 除以 sqrt(K) 后每圈贡献均等；K=1 时除数为 1，与基线逐位相同。
        loop_scale = 1.0 / math.sqrt(self.k_loops)
        for k in range(self.k_loops):
            ek = sinusoidal_loop_embed(k, self.d_model, h.device, h.dtype)
            u = self.core_norm(h + x0 + ek)
            for blk in self.core_layers:
                u = blk(u)
            h = h + loop_scale * g * u
        for blk in self.exit_layers:
            h = blk(h)
        y = self.final_norm(h)
        z4 = self.act_head(y[:, -1, :].float())
        return y, z4

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        _, z4 = self.forward_features(ids)
        return z4


def selftest() -> None:
    """零 GPU 模型不变量自检：参数量一致、双向可见性、前/反向梯度正常。"""
    torch.manual_seed(0)
    counts = {}
    for k in (1, 2, 4, 8):
        mk = Stage1RecTransformer(k_loops=k)
        counts[k] = mk.count_params()
    assert len(set(counts.values())) == 1, f"不同 K 参数量不一致: {counts}"
    n_par = counts[4]
    assert 9_000_000 <= n_par <= 15_000_000, f"参数量异常: {n_par}"
    print(f"[stage1_rec_model] param_count={n_par:,} ({n_par / 1e6:.2f}M), K={counts}", flush=True)

    # 双向可见性断言：只修改序列尾前格子 token，首 token (position 0) 隐状态必须发生变化
    m = Stage1RecTransformer(k_loops=2).eval()
    ids_a = torch.randint(5, 11, (1, SEQ_LEN), dtype=torch.long)
    ids_b = ids_a.clone()
    ids_b[0, -10] = 8 if int(ids_b[0, -10]) != 8 else 6  # 修改画布后半段
    with torch.no_grad():
        ya, za = m.forward_features(ids_a)
        yb, zb = m.forward_features(ids_b)
    diff_pos0 = float((ya[0, 0] - yb[0, 0]).abs().max())
    assert diff_pos0 > 1e-6, f"末位改动未传播到 position 0 (疑似退化为因果掩码): diff={diff_pos0}"
    print(f"[stage1_rec_model] 双向可见性 PASS (pos0 max_diff={diff_pos0:.4e})", flush=True)

    # 合成一步反向梯度校验
    m.train()
    x = torch.randint(1, 36, (2, SEQ_LEN), dtype=torch.long)
    z4 = m(x)
    loss = F.cross_entropy(z4, torch.tensor([0, 3], dtype=torch.long))
    loss.backward()
    grad_norms = [float(p.grad.norm()) for p in m.parameters() if p.requires_grad and p.grad is not None]
    assert len(grad_norms) == sum(1 for p in m.parameters() if p.requires_grad)
    assert all(math.isfinite(g) for g in grad_norms) and float(m.loop_gate.grad.norm()) > 0
    print(f"[stage1_rec_model] 反向梯度 PASS (tensors={len(grad_norms)}, gate_grad={float(m.loop_gate.grad.norm()):.4e})", flush=True)
    print("[stage1_rec_model] selftest PASS", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        selftest()


if __name__ == "__main__":
    main()
