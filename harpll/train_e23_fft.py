# -*- coding: utf-8 -*-
"""E23: 0.8B 全参微调(语言模型各层)对照 E18-ce-margin 的 LoRA 基线。

与 E18-ce-margin(纯交叉熵 + 间隔项)的唯一差别是训练哪些参数:
  - 基线: 冻结全部参数,只训练注入各层的 LoRA(约 934 万参数);
  - 本臂: 不注入 LoRA,训练语言模型各层的权重。词嵌入矩阵保持冻结,它在基线里同样没有训练。
    (本仓库加载的模型只有语言模型,共 752,393,024 个参数,不含视觉编码器;
    输出层与词嵌入是同一个矩阵,所以冻结词嵌入也冻结了输出层。)见预注册 §3。
数据构造、样本顺序、补齐、损失函数全部直接复用 train_e18_soft,不另写一份。
学习率默认 1e-5(基线 LoRA 用 1e-4,全参通常要小一个量级)。

用法(VPS):
  python -m harpll.train_e23_fft --selftest
  python -m harpll.train_e23_fft --max-steps 10 --out out_e23/probe   # 上机前测显存和步时
  python -m harpll.train_e23_fft --out out_e23/R
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll import train_e18_soft as e18
from harpll.t1_value import ACTIONS, _a_ids, load_tok


def set_trainable(model, train_embeddings: bool = False) -> dict:
    """冻结词嵌入矩阵(默认),其余语言模型参数可训练。返回各部分参数量。

    实测本仓库加载的 Qwen3.5-0.8B(AutoModelForCausalLM.from_pretrained)只有语言模型:
    共 752,393,024 个参数、320 个张量,不含视觉编码器,也没有单独的输出层 ——
    输出层与词嵌入是同一个矩阵(绑定)。所以"冻结词嵌入"同时也冻结了输出层。
    """
    counts = {"embeddings": 0, "lm_trainable": 0}
    for n, p in model.named_parameters():
        if "embed_tokens" in n:
            p.requires_grad_(bool(train_embeddings))
            counts["embeddings"] += p.numel()
            if train_embeddings:
                counts["lm_trainable"] += p.numel()
        else:
            p.requires_grad_(True)
            counts["lm_trainable"] += p.numel()
    return counts


def train_fft(seed: int, data_dir: str, tok, cfg, device: str):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(e18.HF_DIR, dtype=torch.bfloat16)
    m.train()
    counts = set_trainable(m, train_embeddings=cfg.train_embeddings)
    if cfg.grad_checkpoint:
        m.gradient_checkpointing_enable()
    m = m.to(device)
    params = [p for p in m.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    head_w = getattr(m, "lm_head", None) or m.model.embed_tokens
    aid_t = torch.tensor([_a_ids(tok)[a] for a in ACTIONS], device=device)

    out_dir = os.path.join(cfg.out, f"seed{seed}", cfg.cond)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    warmup, t0, step = 20, time.time(), 0
    log = []
    print(
        f"[E23] trainable={n_train:,} (embeddings {'trained' if cfg.train_embeddings else 'frozen'} "
        f"{counts['embeddings']:,}) "
        f"lr={cfg.lr} ctx={cfg.ctx} grad_ckpt={cfg.grad_checkpoint} device={device}",
        flush=True,
    )

    for ep in range(cfg.epochs):
        rows = e18.build_rows_e18(data_dir, tok, "train", seed=1000 + ep,
                                  view=(cfg.view or None), ctx=(cfg.ctx or None))
        order = e18.episode_order_e18(rows, rng)
        micro = cfg.micro_batch or 1
        accum = 8 // micro
        opt.zero_grad()
        done = False
        for bi, i0 in enumerate(range(0, len(order), micro)):
            chunk = order[i0:i0 + micro]
            ids, att, msk = e18.pad_batch(chunk, tok)
            ids, att, msk = ids.to(device), att.to(device), msk.to(device)
            h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            loss, ce_m, hi_m, nact = e18.batch_loss(
                chunk, ids, att, msk, h, head_w, aid_t,
                float(cfg.margin_gamma), float(cfg.margin_lambda), use_soft=False,
            )
            (loss / accum).backward()
            if (bi + 1) % accum == 0 or i0 + micro >= len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                lr_now = cfg.lr * min(1.0, (step + 1) / warmup)
                for gp in opt.param_groups:
                    gp["lr"] = lr_now
                opt.step()
                opt.zero_grad()
                step += 1
                if not math.isfinite(float(loss)):
                    raise RuntimeError(f"NaN@E23@seed{seed}@step{step}")
                if step % 20 == 0:
                    peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else 0.0
                    print(f"[E23@{seed}] ep{ep + 1} step{step} loss={float(loss):.4f} "
                          f"ce={float(ce_m):.4f} hinge={float(hi_m):.4f} nact={nact} "
                          f"peak={peak:.2f}GB ({time.time() - t0:.0f}s)", flush=True)
                    log.append({"step": step, "ep": ep + 1,
                                "loss": round(float(loss), 4),
                                "ce": round(float(ce_m), 4),
                                "hinge": round(float(hi_m), 4),
                                "peak_gb": round(peak, 2)})
                if cfg.max_steps and step >= cfg.max_steps:
                    done = True
                    break
        if cfg.max_steps and done:
            break
        if cfg.save_every_epoch and not cfg.max_steps:
            torch.save(m.state_dict(), os.path.join(out_dir, f"{cfg.cond}_ep{ep + 1}.pt"))
        torch.cuda.empty_cache()
        print(f"[E23@{seed}] ep{ep + 1}/{cfg.epochs} 完成 ({time.time() - t0:.0f}s)", flush=True)

    if not cfg.max_steps:
        torch.save(m.state_dict(), os.path.join(out_dir, f"{cfg.cond}_full.pt"))
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else 0.0
    with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"log": log, "peak_gb": round(peak, 3),
                   "trainable": n_train, "counts": counts,
                   "seconds": round(time.time() - t0, 1),
                   "cfg": vars(cfg)}, f, ensure_ascii=False, indent=1)
    return m


def selftest():
    """零 GPU: 可训练范围的划分规则,以及与 E18 损失的一致性。"""
    class _Tiny(torch.nn.Module):
        """模仿真实模型的形状: 只有词嵌入 + 若干层 + 归一化,输出层与词嵌入绑定。"""

        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(5, 3)
            self.model.layers = torch.nn.ModuleList([torch.nn.Linear(3, 3) for _ in range(2)])
            self.model.norm = torch.nn.LayerNorm(3)
            self.lm_head = torch.nn.Linear(3, 5, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight   # 绑定

    m = _Tiny()
    n_all = sum(p.numel() for p in m.parameters())
    n_emb = m.model.embed_tokens.weight.numel()
    c = set_trainable(m, train_embeddings=False)
    assert c["embeddings"] == n_emb == 15, c
    # 可训练 = 全部参数 - 词嵌入(绑定后只算一份)
    assert c["lm_trainable"] == n_all - n_emb, (c, n_all)
    assert set(c) == {"embeddings", "lm_trainable"}
    req = {n: p.requires_grad for n, p in m.named_parameters()}
    assert not req["model.embed_tokens.weight"]
    assert all(req[n] for n in req if ".layers." in n or ".norm." in n)
    print("[selftest] 冻结词嵌入: 可训练", c)

    c2 = set_trainable(m, train_embeddings=True)
    assert c2["lm_trainable"] == n_all, c2
    print("[selftest] 打开词嵌入: 可训练", c2)

    # 损失与 E18 完全同一个函数
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    att = torch.ones_like(ids)
    msk = torch.zeros(1, 4); msk[0, 2] = 1.0
    h = torch.randn(1, 5, 4, requires_grad=True)
    head_w = torch.nn.Linear(4, 8)
    chunk = [{"seq": [1, 2, 3, 4, 5], "n_cpl": 3,
              "ann": {2: ((0,), (1, 2, 3), 0)}}]
    a, *_ = e18.batch_loss(chunk, ids, att, msk, h, head_w, torch.tensor([0, 1, 2, 3]), 2.0, 0.5, use_soft=False)
    a.backward()
    assert h.grad is not None and float(h.grad.norm()) > 0
    print("[selftest] 复用 E18 损失与梯度通过")
    print("[selftest] PASS")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mix_M50_d4_g2d")
    ap.add_argument("--out", default="out_e23/R")
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--view", default="nl_grid2d")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--margin-gamma", type=float, default=2.0)
    ap.add_argument("--margin-lambda", type=float, default=0.5)
    ap.add_argument("--grad-checkpoint", type=int, default=1, help="1=开梯度检查点(省显存)")
    ap.add_argument("--train-embeddings", type=int, default=0, help="0=冻结词嵌入(默认),1=一起训练")
    ap.add_argument("--save-every-epoch", type=int, default=0, help="1=每轮存一份全量权重(体积大)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--selftest", action="store_true")
    cfg = ap.parse_args(argv)
    if cfg.selftest:
        selftest()
        return
    tok = load_tok()
    train_fft(cfg.seed, cfg.data, tok, cfg, cfg.device)


if __name__ == "__main__":
    main()
