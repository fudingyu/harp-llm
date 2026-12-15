# -*- coding: utf-8 -*-
"""K1(D′):oracle 前缀比例扫描 —— 判别能力形状。

对 41–50 的题,给 gold 最短路的 p 前缀,让模型续写 N 条(合法 mask),
看成功率在前缀比例上的"悬崖点":
  p=20–40% 即 >0  -> 局部能力够,方向 B(全轨迹 SFT)有效
  仅 p=80% 才 >0  -> 长程合成是瓶颈
  全 0            -> 表示墙(支持 4B)

与 Stage 1a 的区别:1a 用的是**模型自己的**前缀(得 0/50);这里用 **oracle 前缀**,
才能区分"上下文不对"与"能力不够"。

用法(VPS,需 GPU):
  python -m harpll.d_prime --root out_g1 --seed 20261113 \
      --probs 0.2,0.4,0.6,0.8 --k 8 --out out_k/dprime_u100.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .t1_value import load_model, load_tok, _a_ids, T1Env, state_text, ACTIONS
from .train_t3_grpo import batch_logits, idx4_tensor


def continue_from(model, tok, aid, rec, env, topt, prefix_actions, k,
                  device, temp=1.0):
    """给 prefix 后采样 k 条续写,返回成功条数。"""
    # 重建 prefix 状态序列
    s = env.init_state()
    path = []
    ok_prefix = True
    for a in prefix_actions:
        if a not in env.legal(s):
            ok_prefix = False
            break
        s = env.step(s, a)
        path.append((a, s))
    if not ok_prefix:
        return -1
    if env.is_goal(s):
        return k if len(path) == topt else 0

    i4 = idx4_tensor(aid, device)
    states = [{"s": s, "path": list(path), "done": 0, "ok": 0}
              for _ in range(k)]
    budget = topt + 8
    with torch.no_grad():
        for _ in range(budget):
            alive, texts = [], []
            for tr in states:
                if tr["done"]:
                    continue
                cur = tr["s"]
                if env.is_goal(cur):
                    tr["done"] = 1
                    tr["ok"] = int(len(tr["path"]) == topt)
                    continue
                legal = env.legal(cur)
                if len(tr["path"]) >= budget or not legal:
                    tr["done"] = 1
                    continue
                texts.append(state_text(rec, tr["path"])
                             + f"第{len(tr['path']) + 1}步: ")
                alive.append((tr, legal))
            if not alive:
                break
            mrows = [[1.0 if a in lg else 0.0 for a in ACTIONS]
                     for (_tr, lg) in alive]
            lgs = batch_logits(model, tok, texts, device)[:, i4]
            mt = torch.tensor(mrows, device=device)
            pm = torch.softmax((lgs + (mt - 1.0) * 1e9) / temp, -1)
            for b, (tr, lg) in enumerate(alive):
                ai = int(torch.multinomial(pm[b], 1))
                a = ACTIONS[ai]
                ns = env.step(tr["s"], a)
                tr["path"].append((a, ns))
                tr["s"] = ns
    return sum(tr["ok"] for tr in states)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out_g1")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--data", default="data/ood_len3")
    ap.add_argument("--split", default="ood_len3")
    ap.add_argument("--probs", default="0.2,0.4,0.6,0.8")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs
            if r["split_role"] == args.split and r["family"] == "T1"]
    if args.limit:
        pool = pool[:args.limit]
    print(f"[D'] pool={len(pool)} k={args.k} probs={args.probs}", flush=True)

    m = load_model(args.root, args.seed, "F0", args.device)
    tok = load_tok()
    aid = _a_ids(tok)

    out = {"root": args.root, "seed": args.seed, "split": args.split,
           "k": args.k, "rows": []}
    for p in [float(x) for x in args.probs.split(",")]:
        n_ok = n_valid = 0
        per = []
        for rec in pool:
            env = T1Env(rec["params"])
            s0 = env.init_state()
            topt = env.bfs(s0)
            gold = rec["answer"]["actions"]
            if topt is None or not gold:
                continue
            plen = max(1, int(round(len(gold) * p)))
            pre = gold[:plen]
            c = continue_from(m, tok, aid, rec, env, topt, pre, args.k,
                              args.device)
            if c < 0:
                continue
            n_valid += 1
            n_ok += int(c > 0)
            per.append({"sample_id": rec["sample_id"], "topt": topt,
                        "prefix_len": plen, "n_succ": c, "k": args.k})
        row = {"p": p, "n_problems": n_valid,
               "n_any_success": n_ok,
               "rate": round(n_ok / max(n_valid, 1), 4),
               "mean_succ": round(sum(x["n_succ"] for x in per)
                                  / max(len(per), 1), 3)}
        out["rows"].append(row)
        print(f"[D'] p={p}: {row}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[D'] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
