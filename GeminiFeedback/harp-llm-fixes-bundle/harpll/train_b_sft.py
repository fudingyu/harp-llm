# -*- coding: utf-8 -*-
"""K2:SFT on A* 全轨迹 + 后缀截断增广数据。

与 H2b 的区别:H2b 用的是**策略自己的成功轨迹**(策略不会走的动作永远学不到);
这里用 **gold 最短路**(含策略从不选择的动作),并做后缀截断把深带状态
大量注入训练集。

用法(VPS):
  python -m harpll.train_b_sft --init-root out_v8 --out-root out_k/b_v8 \
      --seed 20261113 --epochs 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from .o1_gate2 import inject_lora, HF_DIR, lora_rank, lora_alpha
from .o1_cot import build_rows
from .t1_value import load_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bsft")
    ap.add_argument("--replay-data", default="data/pilot_v8")
    ap.add_argument("--init-root", default="out_v8")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--mix", type=float, default=0.3)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--mlmu-k", type=int, default=0,
                    help=">0 时用 MLM-U 前瞻目标(每行预测未来 k 步),否则基线 cot")
    ap.add_argument("--rel-format", action="store_true",
                    help="步骤行改用 '还剩 d 步'(BFS 距离,oracle 辅助)代替绝对步号")
    ap.add_argument("--chunk", type=int, default=0,
                    help=">0 时每 chunk 步插入 [重规划] 行(实验 9);须与评测端同值")
    ap.add_argument("--view", default="",
                    help="强制视角(如 S3 的 nl_frontier)。空=按 VIEWS 随机。"
                         "**必须与评测端一致**,否则训练/推理分布偏移")
    ap.add_argument("--ctx", type=int, default=0,
                    help="序列长度上限(0=默认 640)。S3 需 1280,否则前沿表被左截断")
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dt = getattr(torch, args.dtype)

    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=dt)
    inject_lora(m, r=lora_rank(), alpha=lora_alpha())
    ck = os.path.join(args.init_root, f"seed{args.seed}", "F0", "F0_lora.pt")
    if args.init_root in ("none", "", "-"):
        print("[B] init none(从基座 + 零初始化 LoRA 开始)", flush=True)
    else:
        sd = torch.load(ck, map_location="cpu")
        msd = dict(m.named_parameters())
        hit = 0
        miss = []
        with torch.no_grad():
            for k, v in sd.items():
                if k in msd:
                    msd[k].copy_(v.to(msd[k].dtype))
                    hit += 1
                else:
                    miss.append(k)
        if hit != len(sd):
            raise RuntimeError(f"[B] checkpoint mismatch {hit}/{len(sd)}, missing={miss[:5]}")
        print(f"[B] init {args.init_root} 装载 {hit}/{len(sd)}", flush=True)

    tok = load_tok()
    if args.mlmu_k > 0:
        from .mlm_u import build_rows_mlmu
        rows = build_rows_mlmu(args.data, tok, "train", k=args.mlmu_k,
                               seed=777)
        std = build_rows_mlmu(args.replay_data, tok, "train",
                             k=args.mlmu_k, seed=777)
        print(f"[B] MLM-U k={args.mlmu_k}", flush=True)
    else:
        _v = args.view or None
        _c = args.ctx or None
        rows = build_rows(args.data, tok, "train", fmt="cot", seed=777,
                          rel=args.rel_format, chunk=args.chunk, view=_v, ctx=_c)
        std = build_rows(args.replay_data, tok, "train", fmt="cot", seed=777,
                         rel=args.rel_format, chunk=args.chunk, view=_v, ctx=_c)
    print(f"[B] rows={len(rows)} replay={len(std)}", flush=True)

    m.to(args.device).train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    head = getattr(m, "lm_head", None) or m.model.embed_tokens
    t0, step = time.time(), 0
    n_batches = (len(rows) + args.micro - 1) // args.micro
    log = []
    for ep in range(args.epochs):
        rng.shuffle(rows)
        opt.zero_grad()
        acc = 0
        acc_loss = 0.0
        for idx_r, row_item in enumerate(rows):
            if args.mix > 0 and std and rng.random() < args.mix:
                seq, ncpl, _, _ = std[rng.randrange(len(std))]
            else:
                seq, ncpl, _, _ = row_item
            if len(seq) < 4:
                continue
            ids = torch.tensor([seq], device=args.device)
            h = m.model(input_ids=ids).last_hidden_state
            start_pos = max(0, len(seq) - ncpl - 1)
            pos = torch.arange(start_pos, len(seq) - 1, device=args.device)
            if len(pos) == 0:
                continue
            sel = head(h[0, pos]).float()
            loss = torch.nn.functional.cross_entropy(sel, ids[0, pos + 1])
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"NaN@{step}")
            (loss / max(1, args.micro)).backward()
            acc_loss += float(loss.detach())
            acc += 1
            if acc >= args.micro or idx_r == len(rows) - 1:
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                lr = args.lr * min(1.0, (step + 1) / 20)
                for gp in opt.param_groups:
                    gp["lr"] = lr
                opt.step()
                opt.zero_grad()
                mean_l = acc_loss / max(acc, 1)
                step += 1
                acc = 0
                acc_loss = 0.0
                if step % 50 == 0:
                    print(f"[B] ep{ep+1} step{step}/{n_batches*args.epochs} "
                          f"loss={mean_l:.4f} ({time.time()-t0:.0f}s)",
                          flush=True)
                    log.append({"step": step, "loss": round(mean_l, 4)})

    out = os.path.join(args.out_root, f"seed{args.seed}", "F0")
    os.makedirs(out, exist_ok=True)
    keep = {k: v.detach().cpu() for k, v in m.named_parameters()
            if v.requires_grad}
    torch.save(keep, os.path.join(out, "F0_lora.pt"))
    with open(os.path.join(out, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "steps": step, "log": log[-40:]},
                  f, ensure_ascii=False, indent=1)
    print(f"[B] saved {out}/F0_lora.pt ({step} steps)", flush=True)


if __name__ == "__main__":
    main()
