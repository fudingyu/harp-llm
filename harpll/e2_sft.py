# -*- coding: utf-8 -*-
"""E2: 搜索样轨迹蒸馏 SFT(PLEREG v5 §10.4, 2026-11-23 冻结)。

数据契约: e2_data/samples.jsonl 每行 = train 行复制 + "steps_override"
(搜索样步骤文本, 与 fmt=cot 步骤行同构)。本地 CPU 产数(E2_DATA_READY 标记)。
训练: v8 F0 ckpt 续起, LoRA r16/alpha32 不变, 2 ep, lr 1e-4(SFT 同),
micro-batch 8, head="nl"(全部评测 prompt 都是 nl 视图), CE 掩码=完成区。
终档写 F0_lora.pt(评测工具路径兼容)。

用法(VPS):
  python -m harpll.e2_sft --seed 20261113 --data e2_data --out out_e2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .o1_gate2 import inject_lora, HF_DIR, ANS_MARK
from .o1_cot import STEPS_MARK
from . import pilot as cpu_pilot

R, ALPHA = 16, 32.0


def build_rows(data_dir, tok):
    """行 = nl 头 + 步骤头 + steps_override + 答案标记 + 答案 + EOS。"""
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    rows = []
    for r in recs:
        head = r["views"]["nl"]
        # 不可达行(无轨迹)与 F0 同格式: 无步骤块,直接答案
        mid = STEPS_MARK + r["steps_override"] + "\n" \
            if r.get("steps_override") else ""
        text = head + mid + ANS_MARK + cpu_pilot.answer_text(r)
        ids = tok(text)["input_ids"] + [tok.eos_token_id]
        n_cpl = len(ids) - len(tok(head)["input_ids"])
        seq = ids[-640:]
        n_cpl = min(n_cpl, len(seq) - 2)
        rows.append((seq, n_cpl, r))
    return rows


def batch_pad(rows, tok):
    T = max(len(r[0]) for r in rows)
    pad = tok.eos_token_id
    ids = torch.full((len(rows), T), pad, dtype=torch.long)
    att = torch.zeros(len(rows), T, dtype=torch.long)
    msk = torch.zeros(len(rows), T - 1)
    for i, (seq, na, _) in enumerate(rows):
        L = len(seq)
        ids[i, :L] = torch.tensor(seq)
        att[i, :L] = 1
        msk[i, L - 1 - na:L - 1] = 1.0
    return ids, att, msk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="e2_data")
    ap.add_argument("--out", default="out_e2")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--init-ckpt", default=None,
                    help="默认 out_v8/seed{seed}/F0/F0_lora.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = args.seed
    out_dir = os.path.join(args.out, f"seed{seed}", "F0")
    os.makedirs(out_dir, exist_ok=True)
    init = args.init_ckpt or os.path.join("out_v8", f"seed{seed}", "F0",
                                          "F0_lora.pt")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.train()
    inject_lora(m, r=R, alpha=ALPHA)
    sd = torch.load(init, map_location="cpu")
    msd = dict(m.named_parameters())
    hit = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
                hit += 1
    print(f"[e2] seed{seed} init 装载 {hit}/{len(sd)}: {init}", flush=True)
    m = m.to(device)
    head_w = getattr(m, "lm_head", None) or m.model.embed_tokens
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)

    rows = build_rows(args.data, tok)
    print(f"[e2] seed{seed} 数据 {len(rows)} 行 device={device}", flush=True)
    rng = np.random.default_rng(seed)
    warmup = 20
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        order = rng.permutation(len(rows))
        for i0 in range(0, len(order), args.micro):
            chunk = [rows[j] for j in order[i0:i0 + args.micro]]
            ids, att, msk = batch_pad(chunk, tok)
            ids, att, msk = ids.to(device), att.to(device), msk.to(device)
            h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            pos = msk.nonzero(as_tuple=True)
            sel = head_w(h[pos[0], pos[1]]).float()
            tgt = ids[:, 1:][pos]
            loss = torch.nn.functional.cross_entropy(
                sel, tgt, reduction="sum") / msk.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr_now = args.lr * min(1.0, (step + 1) / warmup)
            for gp in opt.param_groups:
                gp["lr"] = lr_now
            opt.step()
            step += 1
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"NaN@seed{seed}@step{step}")
            if step % 20 == 0:
                print(f"[e2] seed{seed} ep{ep+1} step{step} "
                      f"loss={float(loss):.4f} ({time.time()-t0:.0f}s)",
                      flush=True)
        torch.save({n: p.detach().clone().cpu()
                    for n, p in m.named_parameters() if p.requires_grad},
                   os.path.join(out_dir, f"e2_ep{ep+1}.pt"))
        torch.cuda.empty_cache()
    final_sd = {n: p.detach().clone().cpu()
                for n, p in m.named_parameters() if p.requires_grad}
    torch.save(final_sd, os.path.join(out_dir, "e2_final.pt"))
    torch.save(final_sd, os.path.join(out_dir, "F0_lora.pt"))
    print(f"[e2] seed{seed} 完成 ({time.time()-t0:.0f}s) -> {out_dir}",
          flush=True)


if __name__ == "__main__":
    main()
