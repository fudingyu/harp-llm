# -*- coding: utf-8 -*-
"""O1 Gate 1 mini-spike(CPU 路径,零安装):LoRA 数值 sanity + 吞吐实测。

目的:不 pip 装任何包的前提下验证
  ① Qwen3.5-0.8B 文本塔 + 手写 LoRA(r=16, q/k/v/o) 前向反向数值正常
  ② 实测 CPU tok/s → 墙钟换算(路径 B 的数字;路径 A/ROCm 需装 wheel,另批)
③ loss 在 pilot 数据上可降(LoRA 教学可行性前置证据)

用法:
  python -m harpll.o1_spike_cpu --steps 3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import pilot as cpu_pilot

HF_DIR = r"C:\Users\fdy10\Downloads\LLM\Qwen3.5-0.8B-hf"
R, ALPHA = 16, 32.0


class LoraLine(nn.Module):
    """y = W0 x + (α/r)·B(A x)。A/B 各自初始化(高斯/零,标准做法)。"""

    def __init__(self, base: nn.Linear, r=R, alpha=ALPHA):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)


def inject_lora(model, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
    # 先全冻结再注入(否则未匹配层保持可训练=退化成全量微调——混合架构里
    # 只有全注意力层有 q/k/v/o_proj,18 层线性注意力层模块名不同,天然不匹配)
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and any(
                name.endswith("." + t) for t in targets):
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.rsplit(".", 1)[1], LoraLine(mod))
            n += 1
    return n


def build_batch(data_dir, tok, bs=4, seed=20261113):
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    train = [r for r in recs if r["split_role"] == "train"]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train), size=bs, replace=False)
    seqs, tgt_lens = [], []
    for i in idx:
        r = train[i]
        text = r["views"]["nl"] + "\n" + "答案：" + cpu_pilot.answer_text(r)
        ids = tok(text, return_tensors=None)["input_ids"]
        # 答案区 = "答案："之后(供 loss mask;数值探针先做全序列 CE 也够,
        # 这里按 pilot 口径只算答案区,更贴近真实训练)
        n_ans = len(tok("答案：" + cpu_pilot.answer_text(r))["input_ids"])
        seqs.append(ids[-400:])
        tgt_lens.append(min(n_ans, len(ids)))
    T = max(len(s) for s in seqs)
    pad = tok.eos_token_id or 0
    ids = torch.tensor([s + [pad] * (T - len(s)) for s in seqs])
    mask = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs])
    return ids, mask, tgt_lens


def answer_ce(logits, ids, tgt_lens):
    """答案区 CE 均值(pilot 口径:logits[t-1] 预测 ids[t],t 在答案区尾部)。"""
    lg = logits[:, :-1, :]
    tg = ids[:, 1:]
    ce = nn.functional.cross_entropy(
        lg.reshape(-1, lg.size(-1)), tg.reshape(-1), reduction="none")
    ce = ce.view(ids.size(0), -1)
    m = torch.zeros_like(ce)
    Tm1 = ids.size(1) - 1
    for b, tl in enumerate(tgt_lens):
        m[b, Tm1 - tl:Tm1] = 1.0  # 答案区=序列尾部 tl 个 token
    return (ce * m).sum() / m.sum().clamp(min=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--bs", type=int, default=4)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    print("[load] bf16→fp32 CPU 加载中...")
    t0 = time.time()
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.float32)
    m.train()
    print(f"[load] {time.time() - t0:.0f}s")

    n_lora = inject_lora(m)
    lora_params = [p for p in m.parameters() if p.requires_grad]
    n_par = sum(p.numel() for p in lora_params)
    print(f"[lora] 注入 {n_lora} 个线性层,可训练 {n_par/1e6:.2f}M "
          f"({n_par / sum(p.numel() for p in m.parameters()) * 100:.1f}% of 总参数)")

    ids, mask, tgt_lens = build_batch(args.data, tok, args.bs)
    n_tok = int(mask.sum())
    print(f"[batch] bs={args.bs} T={ids.shape[1]} 有效token={n_tok}")

    opt = torch.optim.AdamW(lora_params, lr=1e-4)
    total_t, losses = 0.0, []
    for step in range(1, args.steps + 1):
        t0 = time.time()
        opt.zero_grad()
        out = m(input_ids=ids, attention_mask=mask)
        loss = answer_ce(out.logits, ids, tgt_lens)
        loss.backward()
        gn = sum((p.grad ** 2).sum().item() for p in lora_params if
                 p.grad is not None) ** 0.5
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        dt = time.time() - t0
        total_t += dt
        losses.append(float(loss))
        print(f"[step {step}] loss={float(loss):.4f} grad_norm={gn:.3f} "
              f"{dt:.1f}s → {n_tok / dt:.1f} tok/s(batch 有效)")
    tps = n_tok / (total_t / args.steps)
    per_cond_h = 3.5e6 / tps / 3600
    print(f"[吞吐] {tps:.1f} tok/s → 单条件(3.5M tok) ≈ {per_cond_h:.1f}h, "
          f"矩阵 18 格 ≈ {per_cond_h * 18 / 24:.1f} 天")
    print(f"[判读] loss {'下降' if losses[-1] < losses[0] else '未降'}: "
          f"{losses}")


if __name__ == "__main__":
    main()
