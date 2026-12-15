# -*- coding: utf-8 -*-
"""P0(2026-11-28):插值抢救 T2L 崩溃 ckpt(同 seed WiSE-FT 式)。

W(α) = α·W_v8 + (1−α)·W_pref;α=1.0 即 v8(harness 一致性检查,预期 0.60)。
每 α 对 ood_len 50 题跑无门控 greedy 动作 rollout,报 success/top1-opt/熵。
判据冻结于 docs/PREREG-T3-GRPO-2026-11-28.md §13.1。

用法(VPS):
  python -m harpll.t2l_interp --seed 20261113 \
      --alphas 1.0,0.7,0.5,0.3 --out out_t3/p0_interp.json
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

from .o1_gate2 import inject_lora, HF_DIR, lora_rank, lora_alpha
from .t1_value import T1Env, load_tok, _a_ids, model_action_probs, ACTIONS


def greedy_rollout(m, tok, rec, device, aid):
    """与 t0_stepgate.run_cond('greedy') 同逻辑(设备参数化)。"""
    env = T1Env(rec["params"])
    s = env.init_state()
    topt = env.bfs(s)
    stats = []
    if topt is None:
        return 0, []
    path = []
    for _ in range(min(topt + 8, 100)):
        if env.is_goal(s) and len(path) >= topt:
            break
        legal = env.legal(s)
        if not legal:
            break
        p = model_action_probs(m, tok, rec, path, device, aid)
        top = max(legal, key=lambda a: p[a])
        dcur = env.bfs(s)
        opt = [a for a in legal if env.bfs(env.step(s, a)) == dcur - 1] \
            if dcur is not None else []
        stats.append({"opt": int(top in opt),
                      "ent": -sum(p[a] * math.log(p[a] + 1e-12)
                                  for a in legal)})
        s = env.step(s, top)
        path.append((top, s))
    return int(env.is_goal(s) and len(path) == topt), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--split", default="ood_len")
    ap.add_argument("--specs", default="",
                    help='多带: "ood_len:data/pilot_v8,ood_len2:data/ood_len2,ood_len3:data/ood_len3"'
                         "(给出时忽略 --split/--data)")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--v8", default="out_v8")
    ap.add_argument("--pref", default="out_t2")
    ap.add_argument("--alphas", default="1.0,0.7,0.5,0.3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    if args.specs:
        specs = []
        for piece in args.specs.split(","):
            sp, dd = piece.split(":")
            recs = [json.loads(l) for l in
                    open(os.path.join(dd, "samples.jsonl"), encoding="utf-8")]
            pool = [r for r in recs
                    if r["split_role"] == sp and r["family"] == "T1"]
            if args.limit:
                pool = pool[:args.limit]
            specs.append((sp, pool))
            print(f"[p0] {sp}: n={len(pool)}", flush=True)
        pool = None
    else:
        recs = [json.loads(l) for l in
                open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
        pool = [r for r in recs
                if r["split_role"] == args.split and r["family"] == "T1"]
        if args.limit:
            pool = pool[:args.limit]
        specs = [(args.split, pool)]
    print(f"[p0] alphas={args.alphas}", flush=True)

    sd_v8 = torch.load(os.path.join(args.v8, f"seed{args.seed}", "F0",
                                    "F0_lora.pt"), map_location="cpu")
    sd_pref = torch.load(os.path.join(args.pref, f"seed{args.seed}", "F0",
                                      "F0_lora.pt"), map_location="cpu")
    keys = [k for k in sd_v8 if k in sd_pref]
    print(f"[p0] v8 tensors={len(sd_v8)} pref={len(sd_pref)} shared={len(keys)}",
          flush=True)

    m = AutoModelForCausalLM.from_pretrained(
        HF_DIR, dtype=getattr(torch, args.dtype))
    inject_lora(m, r=lora_rank(), alpha=lora_alpha())
    msd = dict(m.named_parameters())
    tok = load_tok()
    aid = _a_ids(tok)

    out = {"seed": args.seed, "alphas": args.alphas, "specs": [],
           "rows": []}
    for al in [float(x) for x in args.alphas.split(",")]:
        with torch.no_grad():
            for k in keys:
                msd[k].copy_((al * sd_v8[k].float()
                              + (1 - al) * sd_pref[k].float()
                              ).to(msd[k].dtype))
        m.to(args.device).eval()
        for sp, spool in specs:
            oks, ents, opts = [], [], 0
            for i, rec in enumerate(spool):
                ok, stats = greedy_rollout(m, tok, rec, args.device, aid)
                oks.append(ok)
                for st in stats:
                    ents.append(st["ent"])
                    opts += st["opt"]
            row = {"alpha": al, "split": sp, "n": len(spool),
                   "success": round(sum(oks) / max(len(spool), 1), 4),
                   "top1_opt": round(opts / max(len(ents), 1), 4),
                   "entropy": round(sum(ents) / max(len(ents), 1), 4)}
            out["rows"].append(row)
            print(f"[p0] == alpha={al} {sp} {row}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[p0] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
