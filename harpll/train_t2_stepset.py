# -*- coding: utf-8 -*-
"""T2 训练:从 v8 续训,步级集合损失 + 原数据 CE 混合。

每个 DAgger 样本: prompt = state_text(rec, path), 目标 = 保距动作集 A*。
损失 = -logsumexp_{a∈A*} logit(a) + logsumexp_{a∈ACTIONS} logit(a)
(集合似然: 任一保距动作都被接受;不强迫单一路径)

用法(VPS):
  python -m harpll.train_t2_stepset --seed 20261113 \
      --dagger out_t2/dagger_s13.jsonl --out-root out_t2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from .o1_gate2 import inject_lora, HF_DIR
from .o1_cot import build_rows
from .t1_value import load_tok, _a_ids, state_text, ACTIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--dagger", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--loss", choices=("set", "pref"), default="set")
    ap.add_argument("--mix", type=float, default=0.3,
                    help="标准 CoT CE 混合比例(防遗忘)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--recs-extra", default="",
                    help="额外 recs 目录(逗号分隔;长路径 train)")
    ap.add_argument("--out-root", default="out_t2")
    args = ap.parse_args()

    device = "cuda"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    recs = {json.loads(l)["sample_id"]: json.loads(l)
            for l in open(os.path.join(args.data, "samples.jsonl"),
                          encoding="utf-8")}
    if args.recs_extra:
        for d in args.recs_extra.split(","):
            for line in open(os.path.join(d, "samples.jsonl"),
                             encoding="utf-8"):
                rr = json.loads(line)
                recs[rr["sample_id"]] = rr
    exs = []
    for line in open(args.dagger, encoding="utf-8"):
        d = json.loads(line)
        for e in d["examples"]:
            e["sample_id"] = d["sample_id"]
            exs.append(e)
    if args.limit:
        exs = exs[:args.limit]
    if args.loss == "pref":
        exs = [e for e in exs if not e["is_opt"]]
        weighted = []
        for e in exs:
            w = 8
            if e.get("topt") and e["step"] / max(e["topt"], 1) > 0.6:
                w += 2
            weighted.extend([e] * w)
        exs = weighted
    else:
        exs = [e for e in exs if True]
    print(f"[t2] examples={len(exs)} (weighted) mix={args.mix}", flush=True)

    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    inject_lora(m, r=16, alpha=32)
    sd = torch.load(os.path.join("out_v8", f"seed{args.seed}", "F0",
                                 "F0_lora.pt"), map_location="cpu")
    msd = dict(m.named_parameters())
    hit = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
                hit += 1
    print(f"[t2] v8 装载 {hit}/{len(sd)}", flush=True)
    m.to(device).train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    tok = load_tok()
    aid = _a_ids(tok)
    head = getattr(m, "lm_head", None) or m.model.embed_tokens

    std_rows = build_rows(args.data, tok, "train", fmt="cot", seed=777)
    print(f"[t2] std rows={len(std_rows)}", flush=True)
    step, t0, log = 0, time.time(), []
    for ep in range(args.epochs):
        order = list(range(len(exs)))
        rng.shuffle(order)
        for bi, j in enumerate(order):
            use_std = args.mix > 0 and rng.random() < args.mix
            if use_std:
                seq, ncpl, _, _ = std_rows[rng.randrange(len(std_rows))]
                ids = torch.tensor([seq], device=device)
                if len(seq) < 4:
                    continue
                h = m.model(input_ids=ids).last_hidden_state
                pos = torch.arange(len(seq) - ncpl - 1, len(seq) - 1,
                                   device=device)
                sel = head(h[0, pos]).float()
                tgt = ids[0, pos + 1]
                loss = torch.nn.functional.cross_entropy(sel, tgt)
            else:
                e = exs[j]
                rec = recs[e["sample_id"]]
                path = [(a, (s[0], s[1], bool(s[2])))
                        for a, s in zip(e["path_actions"], e["path_states"])]
                text = state_text(rec, path)
                ids = tok(text)["input_ids"]
                if len(ids) < 4:
                    continue
                h = m.model(input_ids=torch.tensor([ids], device=device)
                            ).last_hidden_state[0, -1]
                logits = head(h).float()
                sel = torch.stack([logits[aid[a]] for a in ACTIONS])
                if args.loss == "pref":
                    if e["is_opt"]:
                        continue
                    opt_l = max(logits[aid[a]] for a in e["opt"])
                    stu_l = logits[aid[e["student"]]]
                    loss = torch.nn.functional.softplus(stu_l - opt_l + 0.5)
                else:
                    mask = torch.tensor([a in e["opt"] for a in ACTIONS],
                                        device=device, dtype=torch.bool)
                    if not mask.any() or mask.all():
                        continue
                    loss = (-torch.logsumexp(sel[mask], 0)
                            + torch.logsumexp(sel, 0))
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr = args.lr * min(1.0, (step + 1) / 20)
            for gp in opt.param_groups:
                gp["lr"] = lr
            opt.step()
            opt.zero_grad()
            step += 1
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"NaN@{step}")
            if step % 20 == 0:
                log.append({"step": step, "loss": round(float(loss), 4),
                            "std": int(use_std)})
                print(f"[t2] ep{ep+1} step{step} loss={float(loss):.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    out = os.path.join(args.out_root, f"seed{args.seed}", "F0")
    os.makedirs(out, exist_ok=True)
    keep = {k: v.detach().cpu() for k, v in m.named_parameters()
            if v.requires_grad}
    torch.save(keep, os.path.join(out, "F0_lora.pt"))
    json.dump({"seed": args.seed, "examples": len(exs), "steps": step,
               "lr": args.lr, "mix": args.mix, "log": log[-50:]},
              open(os.path.join(out, "train_log.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[t2] saved {out}/F0_lora.pt ({len(keep)} tensors, {step} steps)",
          flush=True)


if __name__ == "__main__":
    main()
