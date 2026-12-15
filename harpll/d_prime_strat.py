# -*- coding: utf-8 -*-
"""实验 5:D′ 按"绕行步/非绕行步"分层,判断绕行弱点在能力层还是数据层。

背景(docs/DETOUR-HOTSPOT-2026-12-03.md):
  绕行步(正解让曼哈顿 +1 的 forced 步)hazard 25.00% vs 靠近步 2.68%,p=1.9e-06。
  训练集 0/1500 题含 ≥2 个绕行步,深带 40/50 题含 ≥2 个。

本实验要回答的问题:
  模型在"绕行步之后"的续写正确率,是否显著低于"非绕行步之后"?
    - 若 q_detour ≤ q_normal − 0.05 ⇒ 弱点在**模型能力**里(即便给了 gold 前缀也续不对)
      ⇒ 实验 4(加数据)预期收益低,应转向实验 7(加权)或架构;
    - 若 q_detour ≈ q_normal ⇒ 弱点纯是"没练过连续绕行"(数据层)
      ⇒ 实验 4 预期收益高。

设计要点(控制变量):
  - **同批题、同 prefix 长度分布**,只改"切断点紧跟哪种步";
  - 对每题的 gold 路径,枚举所有"绕行步之后"与"非绕行步之后"的切断点,
    按相同 prefix_len 配对(用最近邻配对,避免长度混杂);
  - k=8,T=1.0(与既有 D′ 同协议,可直接对比)。

用法(VPS):
  python -m harpll.d_prime_strat --root out_k/best --data data/ood_len3 \
      --split ood_len3 --k 8 --out out/d5/detour_strat.json
"""
from __future__ import annotations

import argparse
import json
import os

from .t1_value import load_model, load_tok, _a_ids, T1Env
from .t1_path import canonical_path
from .geo import keep_actions
from .d_prime import continue_from


def _man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def cut_points(rec, env):
    """返回 (绕行步之后的可切断位置, 非绕行步之后的可切断位置),均已去重。"""
    params = {"w": env.w, "h": env.h, "start": list(env.start),
              "goal": list(env.goal),
              "obstacles": sorted([list(o) for o in env.obs]),
              "gate": env.gate}
    acts, _ = canonical_path(params)
    if not acts:
        return [], []
    s = env.init_state()
    det_after, norm_after = [], []
    for i, a in enumerate(acts, 1):
        keep = keep_actions(env, s)
        is_det = (len(keep) == 1
                  and _man(env, env.step(s, keep[0])) > _man(env, s))
        # 切断点 = 前 i 步(含本步);只在"不是最后一步"时才有续写意义
        if i < len(acts):
            (det_after if is_det else norm_after).append(i)
        s = env.step(s, a)
    return det_after, norm_after


def _nearest(target, pool):
    """在 pool 里找与 target 最接近的值(长度配对用)。"""
    if not pool:
        return None
    return min(pool, key=lambda x: abs(x - target))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--data", default="data/ood_len3")
    ap.add_argument("--split", default="ood_len3")
    ap.add_argument("--k", type=int, default=8)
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
    print(f"[D'strat] pool={len(pool)} k={args.k}", flush=True)

    m = load_model(args.root, args.seed, "F0", args.device)
    tok = load_tok()
    aid = _a_ids(tok)

    pairs = []      # 每题一组配对: (sid, det_len, det_succ, norm_len, norm_succ)
    no_pair = 0
    for rec in pool:
        env = T1Env(rec["params"])
        s0 = env.init_state()
        topt = env.bfs(s0)
        gold = rec["answer"]["actions"]
        if topt is None or not gold:
            continue
        det_after, norm_after = cut_points(rec, env)
        if not det_after or not norm_after:
            no_pair += 1
            continue
        # 长度配对:每个绕行切断点,配一个长度最接近的非绕行切断点
        for dl in det_after:
            nl = _nearest(dl, norm_after)
            if nl is None:
                continue
            cd = continue_from(m, tok, aid, rec, env, topt, gold[:dl],
                               args.k, args.device)
            cn = continue_from(m, tok, aid, rec, env, topt, gold[:nl],
                               args.k, args.device)
            if cd < 0 or cn < 0:
                continue
            pairs.append({"sid": rec["sample_id"], "topt": topt,
                          "det_len": dl, "det_succ": cd,
                          "norm_len": nl, "norm_succ": cn, "k": args.k})

    if not pairs:
        print("[D'strat] 没有可配对样本", flush=True)
        return

    # 按"剩余步数"折算每步正确率: q = (succ/k)^(1/(topt-len))
    def q_of(succ, plen, topt, k):
        rem = max(topt - plen, 1)
        frac = max(succ, 0) / k
        if frac <= 0:
            return 0.0
        return frac ** (1.0 / rem)

    qs_d = [q_of(p["det_succ"], p["det_len"], p["topt"], p["k"]) for p in pairs]
    qs_n = [q_of(p["norm_succ"], p["norm_len"], p["topt"], p["k"]) for p in pairs]
    mean = lambda x: sum(x) / max(len(x), 1)

    # 配对差(同一题内,消除题级异质性)
    diffs = [a - b for a, b in zip(qs_d, qs_n)]
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)

    res = {
        "root": args.root, "split": args.split, "k": args.k,
        "n_pairs": len(pairs), "n_problems_paired": len({p["sid"] for p in pairs}),
        "n_problems_unpairable": no_pair,
        "q_detour": round(mean(qs_d), 4),
        "q_normal": round(mean(qs_n), 4),
        "delta": round(mean(qs_d) - mean(qs_n), 4),
        "mean_paired_diff": round(mean(diffs), 4),
        "n_detour_lower": neg, "n_detour_higher": pos,
        "verdict": ("CAPABILITY" if mean(qs_d) <= mean(qs_n) - 0.05
                    else "DATA_COVERAGE"),
        "pairs": pairs,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[D'strat]", json.dumps({k: v for k, v in res.items() if k != "pairs"},
                                  ensure_ascii=False), flush=True)
    print(f"[D'strat] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
