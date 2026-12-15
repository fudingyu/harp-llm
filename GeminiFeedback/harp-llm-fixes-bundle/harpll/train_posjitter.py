# -*- coding: utf-8 -*-
"""位置抖动训练(§9.5 实验 2):让"第k步"的 k 不再固定在训练分布内。

依据:docs/DEEP-BAND-DIAGNOSIS-2026-12-03.md §9.5、docs/LIT-DEEP-BAND-2026-12-03.md §2.1
  - 实测:后段(第 21 步后)脱轨风险是前段 3 倍,且非几何分布
  - 文献 arXiv:2607.18759:绝对 PE 的失败来自"超范围位置未被约束,头钉在训练范围内的
    固定绝对位置";arXiv:2602.14050:训练期用连续随机位置值可改善外推
  - 与 B-2 的区别:**不需要 oracle**(不用 BFS 距离),推理格式不变

做法:训练时把步骤行的序号整体加一个随机偏移 off ~ U{0..J};推理时 off=0(不变)。
  两种变体:
    all    : 全部行都偏移(最激进)
    tail   : 只对 k >= k0 的行偏移,保留前 k0 步作为语义锚点(推荐)

训练循环与 train_b_sft 完全一致(单序列、hidden+lm_head、warmup),只换数据构造。

用法(VPS):
  python -m harpll.train_posjitter --data data/pilot_v8 --out-root out_j/j1 \
      --seed 20261113 --epochs 12 --lr 1e-4 --jitter 12 --mode tail --k0 5
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from .o1_cot import STEPS_MARK, ANS_MARK, VIEWS, cot_lines
from .t1_value import load_tok
from .o1_gate2 import lora_rank, lora_alpha
from . import pilot as cpu_pilot


def build_rows_jitter(data_dir, tok, split_role, seed=0, jitter=12,
                      mode="tail", k0=5):
    """与 o1_cot.build_rows 同构,只改步骤行的序号(加随机偏移)。

    返回 [(text_head, lines, sample_id)],偏移在**每个 epoch**重新抽
    (见 renumber()),否则 12 个 epoch 看到同一个 off,增强效果大幅削弱。
    """
    with open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8") as f:
        recs = [json.loads(l) for l in f]
    pool = [r for r in recs if r["split_role"] == split_role]
    rng = np.random.default_rng(seed)
    rows = []
    for r in pool:
        if r["answer"].get("unreachable") or not r["answer"].get("actions"):
            continue
        v = rng.choice(VIEWS)
        head = r["views"][v]
        lines = cot_lines(r, 1)
        if not lines:
            continue
        rows.append({"head": head, "lines": lines,
                     "ans": cpu_pilot.answer_text(r),
                     "sample_id": r["sample_id"]})
    return rows


def renumber(row, tok, off, mode="tail", k0=5, ctx=2048):
    """把一个 row 按给定 off 重新编号,返回 (ids, n_cpl)。"""
    lines = row["lines"]
    out = []
    for k, ln in enumerate(lines, 1):
        if mode == "tail" and k < k0:
            out.append(ln)          # 前 k0 步不动(语义锚点)
        else:
            assert ln.startswith(f"第{k}步"), ln[:20]
            out.append(f"第{k + off}步" + ln[len(f"第{k}步"):])
    text = (row["head"] + STEPS_MARK + "\n".join(out) + "\n"
            + ANS_MARK + row["ans"])
    ids = tok(text)["input_ids"] + [tok.eos_token_id]
    n_cpl = len(ids) - len(tok(row["head"])["input_ids"])
    if ctx and len(ids) > ctx:
        ids = ids[-ctx:]
        n_cpl = min(n_cpl, len(ids) - 2)
    return ids, n_cpl


def _base_model(device):
    """基座 + 零初始化 LoRA(不加载任何 ckpt)。"""
    from transformers import AutoModelForCausalLM
    from .o1_gate2 import inject_lora, HF_DIR
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    inject_lora(m, r=lora_rank(), alpha=lora_alpha())
    return m.to(device)


def _load_ckpt(m, root, seed, cond):
    ck = os.path.join(root, f"seed{seed}", cond, f"{cond}_lora.pt")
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
        raise RuntimeError(f"[J] checkpoint mismatch {hit}/{len(sd)}, missing={miss[:5]}")
    print(f"[J] init {root} 装载 {hit}/{len(sd)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--split", default="train")
    ap.add_argument("--init-root", default="none")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--jitter", type=int, default=12)
    ap.add_argument("--mode", choices=["all", "tail"], default="tail")
    ap.add_argument("--k0", type=int, default=5)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tok = load_tok()
    rows = build_rows_jitter(args.data, tok, args.split, seed=args.seed,
                             jitter=args.jitter, mode=args.mode, k0=args.k0)
    print(f"[J] rows={len(rows)} jitter={args.jitter} mode={args.mode} "
          f"k0={args.k0}(偏移每 epoch 重抽)", flush=True)

    if args.init_root in ("none", "", "-"):
        m = _base_model(args.device)
        print("[J] init none(基座 + 零初始化 LoRA)", flush=True)
    else:
        m = _base_model(args.device)
        _load_ckpt(m, args.init_root, args.seed, "F0")

    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    head = getattr(m, "lm_head", None) or m.model.embed_tokens
    t0, step = time.time(), 0
    rng = random.Random(args.seed)
    order = list(range(len(rows)))
    log = []
    for ep in range(args.epochs):
        rng.shuffle(order)
        # 每 epoch 重抽偏移(增强的关键)
        offs = [rng.randint(0, args.jitter) for _ in range(len(rows))]
        for j, idx in enumerate(order):
            row = rows[idx]
            ids_l, ncpl = renumber(row, tok, offs[j], args.mode, args.k0, ctx=args.ctx)
            if len(ids_l) < 4:
                continue
            seq = ids_l
            ids = torch.tensor([seq], device=args.device)
            h = m.model(input_ids=ids).last_hidden_state
            pos = torch.arange(len(seq) - ncpl - 1, len(seq) - 1,
                               device=args.device)
            sel = head(h[0, pos]).float()
            loss = torch.nn.functional.cross_entropy(sel, ids[0, pos + 1])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr = args.lr * min(1.0, (step + 1) / 20)
            for gp in opt.param_groups:
                gp["lr"] = lr
            opt.step()
            opt.zero_grad()
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"NaN@{step}")
            step += 1
            if step % 50 == 0:
                print(f"[J] ep{ep+1} step{step}/{len(rows)*args.epochs} "
                      f"loss={float(loss):.4f} ({time.time()-t0:.0f}s)",
                      flush=True)
                log.append({"step": step, "loss": round(float(loss), 4)})

    out = os.path.join(args.out_root, f"seed{args.seed}", "F0")
    os.makedirs(out, exist_ok=True)
    keep = {k: v.detach().cpu() for k, v in m.named_parameters()
            if v.requires_grad}
    torch.save(keep, os.path.join(out, "F0_lora.pt"))
    json.dump({"args": vars(args), "steps": step, "log": log[-40:]},
              open(os.path.join(out, "train_log.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[J] saved {out}/F0_lora.pt ({step} steps)", flush=True)


if __name__ == "__main__":
    main()
