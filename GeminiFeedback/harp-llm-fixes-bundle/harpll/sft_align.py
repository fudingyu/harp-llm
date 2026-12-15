# -*- coding: utf-8 -*-
"""H2b:对齐 SFT——把 RL 策略的动作成功轨迹自蒸馏进文本通道。

数据:t2long 600 题 × policy 成功轨迹(greedy 1 + 采样 ≤2,序列去重,
逐题上限 3);改写 rec.answer.actions → build_rows 渲染 CoT;
混 30% pilot_v8 原始 CE 防遗忘。

用法(VPS):
  python -m harpll.sft_align --init-root out_g1 --seed 20261113 \
      --out-root out_h --epochs 1
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time

import torch

from .o1_gate2 import inject_lora, HF_DIR, lora_rank, lora_alpha
from .o1_cot import build_rows
from .t1_value import T1Env, load_tok, _a_ids, state_text, ACTIONS
from .train_t3_grpo import batch_logits, idx4_tensor


def rollout_once(model, tok, aid, rec, device, greedy, temp=1.0):
    env = T1Env(rec["params"])
    s = env.init_state()
    topt = env.bfs(s)
    if topt is None:
        return None
    path = []
    for _t in range(topt + 8):
        if env.is_goal(s) and len(path) >= topt:
            break
        legal = env.legal(s)
        if not legal:
            return None
        texts = [state_text(rec, path) + f"第{len(path) + 1}步: "]
        mask = [[1.0 if a in legal else 0.0 for a in ACTIONS]]
        with torch.no_grad():
            lg = batch_logits(model, tok, texts, device)
            mt = torch.tensor(mask, device=device)
            pm = torch.softmax((lg[:, idx4_tensor(aid, device)]
                                + (mt - 1.0) * 1e9) / temp, -1)[0]
        a = ACTIONS[int(torch.argmax(pm))] if greedy \
            else ACTIONS[int(torch.multinomial(pm, 1))]
        s = env.step(s, a)
        path.append((a, s))
    ok = int(env.is_goal(s) and len(path) == topt)
    return [a for a, _ in path] if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-root", default="out_g1")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--data", default="data/t2long")
    ap.add_argument("--replay-data", default="data/pilot_v8")
    ap.add_argument("--k-extra", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--mix", type=float, default=0.3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--sft-data", default="data/h2sft",
                    help="自蒸馏数据输出目录(多 seed 时须区分,避免互相覆盖)")
    ap.add_argument("--out-root", default="out_h")
    args = ap.parse_args()

    device = args.device
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dt = getattr(torch, args.dtype)

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    recs = [r for r in recs if r["family"] == "T1"]

    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=dt)
    inject_lora(m, r=lora_rank(), alpha=lora_alpha())
    sd = torch.load(os.path.join(args.init_root, f"seed{args.seed}", "F0",
                                 "F0_lora.pt"), map_location="cpu")
    msd = dict(m.named_parameters())
    hit, miss = 0, []
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
                hit += 1
            else:
                miss.append(k)
    if hit != len(sd):
        raise RuntimeError(f"[align] checkpoint mismatch {hit}/{len(sd)}, missing={miss[:5]}")
    print(f"[align] {args.init_root} 装载 {hit}/{len(sd)}", flush=True)
    m.to(device).eval()
    tok = load_tok()
    aid = _a_ids(tok)

    # 数据生成:成功轨迹 → 改写 rec
    n_ok = 0
    os.makedirs(args.sft_data, exist_ok=True)
    with open(os.path.join(args.sft_data, "samples.jsonl"), "w", encoding="utf-8") as f:
        for i, rec in enumerate(recs):
            acts = rollout_once(m, tok, aid, rec, device, greedy=True)
            got = []
            if acts:
                got.append(tuple(acts))
            for _ in range(args.k_extra):
                acts = rollout_once(m, tok, aid, rec, device,
                                    greedy=False, temp=1.0)
                if acts and tuple(acts) not in got:
                    got.append(tuple(acts))
            got = got[:3]
            n_ok += len(got)
            for j, seq in enumerate(got):
                r2 = copy.deepcopy(rec)
                r2["answer"]["actions"] = list(seq)
                r2["answer"]["optimal_len"] = len(seq)
                r2["sample_id"] = f"{rec['sample_id']}-A{j}"
                r2["split_role"] = "train"
                f.write(json.dumps(r2, ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"[align] {i + 1}/{len(recs)} 成功轨迹={n_ok}",
                      flush=True)
    print(f"[align] 数据: {n_ok} 条成功轨迹", flush=True)

    # SFT(CE,混 30% 原始)
    rows = build_rows(args.sft_data, tok, "train", fmt="cot", seed=777)
    std_rows = build_rows(args.replay_data, tok, "train", fmt="cot",
                          seed=777)
    print(f"[align] rows={len(rows)} std={len(std_rows)}", flush=True)
    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    head = getattr(m, "lm_head", None) or m.model.embed_tokens
    t0, log = time.time(), []
    step = 0
    accum = 8
    n_steps = max(1, args.epochs * ((len(rows) + accum - 1) // accum))
    for ep in range(args.epochs):
        rng.shuffle(rows)
        opt.zero_grad()
        acc = 0
        acc_loss = 0.0
        for idx_r, row_item in enumerate(rows):
            use_std = args.mix > 0 and std_rows and rng.random() < args.mix
            if use_std:
                seq, ncpl, _, _ = std_rows[rng.randrange(len(std_rows))]
            else:
                seq, ncpl, _, _ = row_item
            if len(seq) < 4:
                continue
            ids = torch.tensor([seq], device=device)
            h = m.model(input_ids=ids).last_hidden_state
            start_pos = max(0, len(seq) - ncpl - 1)
            pos = torch.arange(start_pos, len(seq) - 1, device=device)
            if len(pos) == 0:
                continue
            sel = head(h[0, pos]).float()
            loss = torch.nn.functional.cross_entropy(sel, ids[0, pos + 1])
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"NaN@{step}")
            (loss / accum).backward()
            acc_loss += float(loss.detach())
            acc += 1
            if acc >= accum or idx_r == len(rows) - 1:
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
                if step % 20 == 0:
                    print(f"[align] step{step}/{n_steps} loss="
                          f"{mean_l:.4f} ({time.time() - t0:.0f}s)",
                          flush=True)
                    log.append({"step": step, "loss": round(mean_l, 4)})

    out_dir = os.path.join(args.out_root, f"seed{args.seed}", "F0")
    os.makedirs(out_dir, exist_ok=True)
    keep = {k: v.detach().cpu() for k, v in m.named_parameters()
            if v.requires_grad}
    torch.save(keep, os.path.join(out_dir, "F0_lora.pt"))
    with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "n_data": n_ok, "steps": step,
                   "log": log[-30:]}, f, ensure_ascii=False, indent=1)
    print(f"[align] saved {out_dir}/F0_lora.pt ({step} steps)", flush=True)


if __name__ == "__main__":
    main()
