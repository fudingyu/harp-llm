# -*- coding: utf-8 -*-
"""实验 7:步级 loss 加权 —— 只给"绕行步"的动作 token 加权,不改数据分布。

动机(docs/DETOUR-HOTSPOT-2026-12-03.md):
  绕行步(正解让曼哈顿 +1 的 forced 步)hazard 25.00% vs 靠近步 2.68%,p=1.9e-06。
  当前 `train_b_sft.py:105` 是**逐 token 等权** cross_entropy,而绕行步只占
  forced 步的 5.76% ⇒ 梯度贡献极小,模型自然学成"朝目标走"(曼哈顿贪心偏置)。

  实验 4 的做法是"多见几次"(加数据);本实验是"明确告诉它这几步更重要"(加权重)。
  两者互补:加权更直接针对机制,但有过拟合风险。

关键实现:
  1. 离线用 `geo.keep_actions` 标出每题 gold 路径上"绕行步"的动作字母;
  2. 在构造的文本里定位该动作 token 的位置(按"第k步: <动作>"的行内偏移);
  3. loss = mean( w_i * CE_i ),w_i = W 若该 token 属于绕行步,否则 1。

  只加权**动作字母那个 token**,不加权整行 —— 避免把"走后位置"的数值也加权,
  那会把"绕行"与"坐标记忆"混在一起。

用法(VPS):
  python -m harpll.train_wdet --data data/pilot_v8 --out-root out_w7/w5 \
      --seed 20261113 --epochs 12 --lr 1e-4 --w 5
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
from .o1_cot import STEPS_MARK, ANS_MARK, VIEWS, cot_lines
from .t1_value import load_tok, T1Env
from .t1_path import canonical_path
from .geo import keep_actions
from . import pilot as cpu_pilot


def _man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def detour_flags(rec):
    """返回与 gold actions 等长的布尔列表:该步是否为绕行步。

    非 T1 或无 gold 路径 ⇒ 返回 None(整题不加权)。
    """
    if rec["family"] != "T1":
        return None
    acts = rec["answer"].get("actions")
    if not acts:
        return None
    env = T1Env(rec["params"])
    s = env.init_state()
    flags = []
    for a in acts:
        keep = keep_actions(env, s)
        flags.append(bool(len(keep) == 1
                          and _man(env, env.step(s, keep[0])) > _man(env, s)))
        s = env.step(s, a)
    return flags


def build_rows_weighted(data_dir, tok, split_role, seed=0, w=5.0, ctx=2048):
    """构造 (ids, n_cpl, token_weight_list)。

    weight_list 与 ids 等长,默认 1.0;绕行步的动作字母 token 设为 w。

    定位方式:用 tokenizer 的 offset_mapping 把**字符偏移**精确映射到 token 下标。
    不能用"tok(text[:char_pos]) 的长度"去数 —— 子串重 tokenize 与全文 tokenize
    在 BPE 边界上不保证一致(尤其动作字母前有空格时会被并进同一个 token)。
    """
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split_role]
    rng = random.Random(seed)
    rows, n_weighted_steps, n_offset_miss = [], 0, 0
    for r in pool:
        if r["answer"].get("unreachable") or not r["answer"].get("actions"):
            continue
        v = rng.choice(VIEWS)
        head = r["views"][v]
        lines = cot_lines(r, 1)
        if not lines:
            continue
        text = head + STEPS_MARK + "\n".join(lines) + "\n" + ANS_MARK \
            + cpu_pilot.answer_text(r)

        enc = tok(text, return_offsets_mapping=True)
        ids = enc["input_ids"] + [tok.eos_token_id]
        offs = enc["offset_mapping"]          # [(char_start, char_end), ...]
        n_cpl = len(ids) - len(tok(head)["input_ids"])
        weights = [1.0] * len(ids)

        flags = detour_flags(r)
        if flags and any(flags):
            base_len = len(head + STEPS_MARK)
            cur = base_len
            for i, ln in enumerate(lines):
                if i < len(flags) and flags[i]:
                    act_pos = ln.index(": ") + 2      # 动作字母的行内偏移
                    char_pos = cur + act_pos
                    # 在 offset_mapping 里找包含该字符的 token
                    tidx = None
                    for j, (cs, ce) in enumerate(offs):
                        if cs <= char_pos < ce:
                            tidx = j
                            break
                    if tidx is not None and 0 <= tidx < len(ids):
                        weights[tidx] = w
                        n_weighted_steps += 1
                    else:
                        n_offset_miss += 1
                cur += len(ln) + 1        # +1 = "\n"

        # 长度截断:ids 与 weights 必须同步截,否则权重错位
        if len(ids) > ctx:
            ids = ids[-ctx:]
            weights = weights[-ctx:]
            n_cpl = min(n_cpl, len(ids) - 2)

        rows.append({"ids": ids, "n_cpl": n_cpl, "w": weights,
                     "sid": r["sample_id"]})
    if n_offset_miss:
        print(f"[W] ⚠ offset 未命中 {n_offset_miss} 次(权重漏加)", flush=True)
    return rows, n_weighted_steps


def _base_model(device, dtype):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=dtype)
    inject_lora(m, r=lora_rank(), alpha=lora_alpha())
    return m.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--split", default="train")
    ap.add_argument("--init-root", default="none")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--w", type=float, default=5.0,
                    help="绕行步动作 token 的 loss 权重")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dt = getattr(torch, args.dtype)

    tok = load_tok()
    rows, n_w = build_rows_weighted(args.data, tok, args.split,
                                    seed=777, w=args.w)
    print(f"[W] rows={len(rows)} 加权 token={n_w} w={args.w}", flush=True)
    if n_w == 0:
        raise SystemExit("[W] 没有可加权 token,检查数据是否含 T1 gold 路径")

    m = _base_model(args.device, dt)
    if args.init_root in ("none", "", "-"):
        print("[W] init none(基座 + 零初始化 LoRA)", flush=True)
    else:
        ck = os.path.join(args.init_root, f"seed{args.seed}", "F0", "F0_lora.pt")
        sd = torch.load(ck, map_location="cpu")
        msd = dict(m.named_parameters())
        hit = 0
        with torch.no_grad():
            for k, v in sd.items():
                if k in msd:
                    msd[k].copy_(v.to(msd[k].dtype))
                    hit += 1
        print(f"[W] init {args.init_root} 装载 {hit}/{len(sd)}", flush=True)

    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    head = getattr(m, "lm_head", None) or m.model.embed_tokens
    t0, step = time.time(), 0
    order = list(range(len(rows)))
    log = []
    for ep in range(args.epochs):
        rng.shuffle(order)
        for idx in order:
            row = rows[idx]
            seq = row["ids"]
            if len(seq) < 4:
                continue
            ids = torch.tensor([seq], device=args.device)
            h = m.model(input_ids=ids).last_hidden_state
            n_cpl = row["n_cpl"]
            pos = torch.arange(len(seq) - n_cpl - 1, len(seq) - 1,
                               device=args.device)
            sel = head(h[0, pos]).float()
            tgt = ids[0, pos + 1]
            ce = torch.nn.functional.cross_entropy(sel, tgt, reduction="none")
            # 权重按"预测位置"对齐:预测 pos[j] 时,被预测的 token 是 pos[j]+1
            wv = torch.tensor([row["w"][int(p) + 1] for p in pos.tolist()],
                              device=args.device, dtype=torch.float32)
            loss = (ce * wv).sum() / wv.sum()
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
                print(f"[W] ep{ep+1} step{step}/{len(rows)*args.epochs} "
                      f"loss={float(loss):.4f} ({time.time()-t0:.0f}s)",
                      flush=True)
                log.append({"step": step, "loss": round(float(loss), 4)})

    out = os.path.join(args.out_root, f"seed{args.seed}", "F0")
    os.makedirs(out, exist_ok=True)
    keep = {k: v.detach().cpu() for k, v in m.named_parameters()
            if v.requires_grad}
    torch.save(keep, os.path.join(out, "F0_lora.pt"))
    json.dump({"args": vars(args), "steps": step, "n_weighted_tokens": n_w,
               "log": log[-40:]},
              open(os.path.join(out, "train_log.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[W] saved {out}/F0_lora.pt ({step} steps)", flush=True)


if __name__ == "__main__":
    main()
