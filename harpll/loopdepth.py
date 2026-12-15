# -*- coding: utf-8 -*-
"""实验 11:循环/递归深度(权重内杠杆)——结构改造与 G0 门禁。

设计(预注册 §3):
  取中间层 [lo, hi)(默认 [8,20),共 12 层),把这一段**重复跑 R 轮**,
  写回用零初始化的逐通道门:
      h1 = Mid(h0)                        # 第一遍 = 原模型
      hR = Mid^(R-1)(h1)                  # 额外 R-1 遍
      h_out = h1 + g * (hR - h1),  g 初值 0
  ⇒ G0:g=0 时与未改结构的基座**逐位一致**(R=1 语义),训练后再学 g。
  训练轮数从 {2,3} 采样(2611.29704:训练含 R=1 会让门塌缩);
  评测可扫 K∈{1,2,3,4}(K=1 即原模型,作为同权重对照)。

实现要点(不改前向代码、不复制 mask 逻辑,兼容不同 transformers 版本):
  1. 在 [lo,hi) 每层注册 forward_pre_hook,缓存该层实参(含按层类型的 4D mask);
  2. 在 hi-1 的 forward_hook 里,用缓存实参把 [lo,hi) 再跑 R-1 遍,按上式写回。
  嵌套调用用 busy 标志防重入;结束后清缓存,避免张量跨 batch 泄漏。

G0 校验(本地 CPU,零 GPU):
  python -m harpll.loopdepth --g0 data/pilot_v8 --n 3
"""
from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn as nn


class LoopGate(nn.Module):
    """逐通道门(ReZero 式);E11 零初始化,E11-v2 用 g_init=0.25。"""

    def __init__(self, dim: int, init: float = 0.0):
        super().__init__()
        self.g = nn.Parameter(torch.full((dim,), float(init)))

    def forward(self, x):
        raise RuntimeError("LoopGate 只作参数容器,不应被前向调用")


class LoopController:
    def __init__(self, lang, lo, hi, gate):
        self.lang = lang
        self.layers = lang.layers
        self.lo, self.hi = lo, hi
        self.gate = gate
        self.rounds = 1          # 评测用;训练时每步可改
        self._cache = {}
        self._busy = False
        self._hooks = []

    # ---- 安装 ----
    def install(self):
        for i in range(self.lo, self.hi):
            self._hooks.append(
                self.layers[i].register_forward_pre_hook(
                    self._make_pre(i), with_kwargs=True))
        self._hooks.append(
            self.layers[self.hi - 1].register_forward_hook(self._post))
        return self

    def _make_pre(self, i):
        def hook(mod, args, kwargs):
            self._cache[i] = (args, kwargs)
            return None
        return hook

    def _post(self, mod, args, output):
        if self._busy:            # 嵌套pass:不重入、也不清缓存
            return None
        if self.rounds <= 1:
            self._cache = {}
            return None
        if not torch.is_tensor(output):
            self._cache = {}
            return None
        h1 = output
        self._busy = True
        try:
            h = h1
            for _ in range(2, self.rounds + 1):
                x = h
                for i in range(self.lo, self.hi):
                    a, kw = self._cache[i]
                    x = self.layers[i](x, *a[1:], **kw)
                h = x
            g = self.gate.g.to(h.dtype)
            out = h1 + g * (h - h1)
        finally:
            self._busy = False
            self._cache = {}
        return out

    # ---- 读/控 ----
    def set_rounds(self, r: int):
        self.rounds = max(1, int(r))

    def gate_stats(self):
        g = self.gate.g.detach().float()
        return {"n": int(g.numel()), "mean": float(g.mean()),
                "abs_mean": float(g.abs().mean()),
                "min": float(g.min()), "max": float(g.max()),
                "frac_abs_gt_0.1": float((g.abs() > 0.1).float().mean())}


def text_model(model):
    """取带 .layers 的文本主干。AutoModelForCausalLM 在两种 transformers
    版本下分别返回 Qwen3_5ForCausalLM(.model 即文本主干)或
    Qwen3_5ForConditionalGeneration(.model.language_model)。"""
    obj = model.model
    if hasattr(obj, "layers"):
        return obj
    if hasattr(obj, "language_model"):
        return obj.language_model
    raise AttributeError("找不到带 .layers 的文本主干")


def install_loop(model, lo=8, hi=20, rounds=1, g_init=0.0):
    """在文本主干 layers 上装循环;返回 LoopController。

    同时把 use_cache 关掉:同一层会被调用多次,复用 KV 会写坏缓存。
    我们的训练/评测都是整段前缀重算,不需要 cache。
    g_init: E11=0.0(零初始化);E11-v2=0.25(Hydrogen Q5 规格)。
    """
    lang = text_model(model)
    if hasattr(lang, "loop_controller"):
        raise RuntimeError("loop_controller 已安装,禁止重复 install_loop")
    n = len(lang.layers)
    if not (0 <= lo < hi <= n):
        raise ValueError(f"层区间非法:lo={lo} hi={hi} n={n}")
    gate = LoopGate(lang.config.hidden_size, init=g_init)
    p0 = next(lang.layers[0].parameters())
    gate.to(device=p0.device)   # 模型可能已先 .to(device),门要跟到同一设备
    lang.add_module("loop_gate", gate)
    ctl = LoopController(lang, lo, hi, gate).install()
    lang.config.use_cache = False
    lang.loop_controller = ctl
    ctl.set_rounds(rounds)
    return ctl


def load_loop_state(model, sd, verbose=True, strict=True):
    """把 ckpt 里属于本模型的参数装载进去(LoRA + 门),返回命中数。"""
    msd = dict(model.named_parameters())
    hit, miss = 0, []
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
                hit += 1
            else:
                miss.append(k)
    if verbose:
        print(f"[loop] 装载 {hit}/{len(sd)};缺 {len(miss)} 个键", flush=True)
        if miss:
            print(f"[loop] 例: {miss[:3]}", flush=True)
    if strict and miss:
        raise RuntimeError(f"[loop] 缺失 {len(miss)} 个参数键: {miss[:5]}")
    return hit


# ---------------- G0 门禁 ----------------

def _g0_texts(data_dir, n):
    with open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8") as f:
        recs = [json.loads(l) for l in f]
    pool = [r for r in recs if r.get("family") == "T1"]
    out = []
    for r in pool[:n]:
        out.append(r["views"]["nl"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g0", default="", help="数据目录;给了就跑 G0 一致性门禁")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--lo", type=int, default=8)
    ap.add_argument("--hi", type=int, default=20)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    from .o1_gate2 import HF_DIR
    from .t1_value import load_tok

    torch.set_grad_enabled(False)
    dt = getattr(torch, args.dtype)
    print(f"[g0] load {HF_DIR} {args.dtype} on {args.device}", flush=True)
    tok = load_tok()
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=dt)
    m.to(args.device).eval()
    lang = text_model(m)
    print(f"[g0] layers={len(lang.layers)} types={len(lang.config.layer_types)}",
          flush=True)
    if not args.g0:
        print("[g0] 未给 --g0,只做装载检查", flush=True)
        return

    texts = _g0_texts(args.g0, args.n)
    ids = [tok(t)["input_ids"][:160] for t in texts]
    base = []
    for seq in ids:
        out = m.model(input_ids=torch.tensor([seq], device=args.device))
        base.append(out.last_hidden_state[0, -1].float().cpu())
    print(f"[g0] 基线 {len(base)} 条完成", flush=True)

    ctl = install_loop(m, args.lo, args.hi, rounds=1)
    print(f"[g0] 装好循环层 [{args.lo},{args.hi}) gate=0 rounds=1",
          flush=True)

    res = {}
    for K in (1, 2, 3, 4):
        ctl.set_rounds(K)
        diffs = []
        for seq, b in zip(ids, base):
            out = m.model(input_ids=torch.tensor([seq], device=args.device))
            diffs.append(float((out.last_hidden_state[0, -1].float().cpu()
                                - b).abs().max()))
        res[f"K{K}"] = diffs
        print(f"[g0] K={K} 与基线最大绝对差 {max(diffs):.3e}", flush=True)

    # 开门自检:g=1 时输出必须与基线不同(证明循环真的接上了)
    with torch.no_grad():
        ctl.gate.g.fill_(1.0)
    ctl.set_rounds(2)
    d1 = []
    for seq, b in zip(ids, base):
        out = m.model(input_ids=torch.tensor([seq], device=args.device))
        d1.append(float((out.last_hidden_state[0, -1].float().cpu() - b).abs().max()))
    print(f"[g0] g=1,K=2 与基线最大绝对差 {max(d1):.3e}(必须 >0)", flush=True)
    with torch.no_grad():
        ctl.gate.g.zero_()

    ok = all(max(v) == 0.0 for v in res.values()) and max(d1) > 0
    print(f"[g0] 判据: gate=0 时 K=1..4 逐位一致 且 g=1 时不同 ⇒ "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
