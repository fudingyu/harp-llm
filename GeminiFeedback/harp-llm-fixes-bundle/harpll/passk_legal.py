# -*- coding: utf-8 -*-
"""实验 6b:深带 pass@k —— **带合法动作约束**的采样(修正口径)。

为什么必须重做:
  首次实验 6 用 `harpll/passk.py` 的 `sample_problem`,那是**纯采样、无合法约束**:
  模型每步都可能选非法动作,一旦撞墙就永久脱轨。结果 pass@64 = 0.0,
  但同一 ckpt 的贪心评测是 0.32 —— 差距不可能来自能力,是**口径不一致**。

  贪心评测(`train_t3_grpo.eval_greedy:290-292`)是
  `top = max(legal, key=...)`,**只在合法动作里选**。

  本脚本按同一约束采样:每步先算 legal,把非法动作 logit 置 -inf 再采样。
  这样 pass@k 测的才是"模型的分布里有没有正确答案",而不是"会不会撞墙"。

用法(VPS):
  python -m harpll.passk_legal --root out_k/best --data data/ood_len3 \
      --split ood_len3 --k 64 --out out_d5/passk_legal.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .t1_value import (load_model, load_tok, _a_ids, T1Env, state_text,
                       ACTIONS)
from .train_t3_grpo import batch_logits, idx4_tensor
from .passk import pass_at_k, KS


def sample_legal(model, tok, aid, rec, env, topt, k, device, temp=1.0,
                 budget_extra=8):
    """每步只在合法动作里采样;返回 k 条轨迹各自的 (成功, 长度)。"""
    i4 = idx4_tensor(aid, device)
    s0 = env.init_state()
    states = [{"s": s0, "path": [], "done": 0, "ok": 0} for _ in range(k)]
    budget = (topt or 0) + budget_extra
    with torch.no_grad():
        for _ in range(budget):
            alive, texts, legals = [], [], []
            for tr in states:
                if tr["done"]:
                    continue
                cur = tr["s"]
                if env.is_goal(cur):
                    tr["done"] = 1
                    tr["ok"] = int(len(tr["path"]) == topt)
                    continue
                lg = env.legal(cur)
                if len(tr["path"]) >= budget or not lg:
                    tr["done"] = 1
                    continue
                texts.append(state_text(rec, tr["path"])
                             + f"第{len(tr['path']) + 1}步: ")
                legals.append(lg)
                alive.append(tr)
            if not alive:
                break
            lgs = batch_logits(model, tok, texts, device)[:, i4]
            mask = torch.tensor(
                [[0.0 if a in lg else -1e9 for a in ACTIONS]
                 for lg in legals], device=device)
            pm = torch.softmax((lgs + mask) / temp, -1)
            for b, tr in enumerate(alive):
                ai = int(torch.multinomial(pm[b], 1))
                a = ACTIONS[ai]
                ns = env.step(tr["s"], a)
                tr["path"].append((a, ns))
                tr["s"] = ns
                if env.is_goal(ns):
                    tr["done"] = 1
                    tr["ok"] = int(len(tr["path"]) == topt)
    return [(tr["ok"], len(tr["path"])) for tr in states]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--data", default="data/ood_len3")
    ap.add_argument("--split", default="ood_len3")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs
            if r["split_role"] == args.split and r["family"] == "T1"]
    if args.limit:
        pool = pool[:args.limit]
    print(f"[passk-legal] pool={len(pool)} k={args.k} "
          f"(合法约束采样,与贪心评测同口径)", flush=True)

    m = load_model(args.root, args.seed, "F0", args.device)
    tok = load_tok()
    aid = _a_ids(tok)

    probs = []
    t00 = time.time()
    for pi, r in enumerate(pool):
        env = T1Env(r["params"])
        s0 = env.init_state()
        topt = env.bfs(s0)
        if topt is None:
            continue
        torch.manual_seed(args.seed * 100003 + pi)
        res = sample_legal(m, tok, aid, r, env, topt, args.k, args.device)
        c = sum(ok for ok, _ in res)
        # 自检:若所有轨迹都恰好跑满预算,说明"从未到达目标"——
        # 在带合法掩码的采样下这不正常(贪心若能到,采样也应偶到),
        # 大概率是掩码没生效或 budget 太紧。见 docs/EXP6-CALIBER-ERROR-2026-12-03.md
        if all(L == topt + 8 for _, L in res) and c == 0:
            print(f"[passk-legal] ⚠ {r['sample_id']}: 全部耗尽预算且 0 正确,"
                  f"检查合法性掩码", flush=True)
        probs.append({"sample_id": r["sample_id"],
                      "template_id": r["template_id"],
                      "topt": topt, "c": c, "n": args.k,
                      "mean_len": round(sum(L for _, L in res) / len(res), 1)})
        # 每题都打印:便于判断是"慢"还是"卡住"(之前每 5 题一次,无法区分)
        el = time.time() - t00
        print(f"[passk-legal] {pi+1}/{len(pool)} c={c}/{args.k} "
              f"len={[L for _, L in res][:4]}... "
              f"累计={sum(x['c'] for x in probs)} ({el:.0f}s, {el/(pi+1):.1f}s/题)",
              flush=True)

    if not probs:
        raise SystemExit("[passk-legal] 无有效题")
    curve = {str(k): round(sum(pass_at_k(p["n"], p["c"], k)
                               for p in probs) / len(probs), 4)
             for k in KS if k <= args.k}
    out = {"root": args.root, "seed": args.seed, "split": args.split,
           "k": args.k, "protocol": "legal-masked sampling, T=1.0",
           "n_problems": len(probs),
           "mean_correct_per_problem": round(
               sum(p["c"] for p in probs) / len(probs), 3),
           "pass_at_k": curve, "problems": probs}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[passk-legal] pass@k = {curve}", flush=True)
    print(f"[passk-legal] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
