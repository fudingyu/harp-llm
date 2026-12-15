# -*- coding: utf-8 -*-
"""实验 6:pass@k 按"绕行步数"分组(离线分析,不重新采样)。

动机(docs/DETOUR-HOTSPOT-2026-12-03.md):
  绕行步 hazard 25% vs 靠近步 2.68%。但"错在绕行"有两种可能:
    (a) 模型**根本采不到**正确答案(能力不在分布里);
    (b) 采得到但**贪心选不中**(分布尖峰,选步问题)。
  两者的干预方向完全不同:(a) 要改数据/架构,(b) 解码侧就有救。

本脚本消费 `harpll/passk.py` 的既有输出(每题 c = k 次采样里正确次数),
按该题 gold 路径上的绕行步数分 {0} / {1} / {≥2} 三组,分别重算 pass@k。

为什么能离线做:pass@k 的无偏估计量只依赖 (n, c),
所以只要拿到每题的 c 就能重算,不需要重新采样。

用法:
  python -m harpll.passk_strat --passk out/e0/v8_oodlen.json \
      --data data/ood_len3 --out out/d5/passk_strat.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .passk import pass_at_k, KS
from .t1_value import T1Env
from .t1_path import canonical_path
from .geo import keep_actions


def _man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def n_detour_steps(params):
    """gold 路径上"正解让曼哈顿 +1"的 forced 步数。"""
    env = T1Env(params)
    acts, _ = canonical_path(params)
    if not acts:
        return None
    s = env.init_state()
    n = 0
    for a in acts:
        keep = keep_actions(env, s)
        if len(keep) == 1 and _man(env, env.step(s, keep[0])) > _man(env, s):
            n += 1
        s = env.step(s, a)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passk", required=True, help="harpll/passk.py 的输出 json")
    ap.add_argument("--pool", default="ood_len",
                    help="从 passk 输出里取哪个池")
    ap.add_argument("--data", default="data/ood_len3",
                    help="用于查 params 的数据目录(需含该池的题)")
    ap.add_argument("--split", default="ood_len3")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pk = json.load(open(args.passk, encoding="utf-8"))
    if args.pool not in pk["pools"]:
        print(f"[strat] 可用池: {list(pk['pools'])}", file=sys.stderr)
        sys.exit(2)
    probs = pk["pools"][args.pool]["problems"]

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    det_by_sid = {}
    for r in recs:
        if r["split_role"] != args.split:
            continue
        n = n_detour_steps(r["params"])
        if n is not None:
            det_by_sid[r["sample_id"]] = n

    groups = {"det0": [], "det1": [], "det2plus": []}
    missing = 0
    for p in probs:
        sid = p["sample_id"]
        if sid not in det_by_sid:
            missing += 1
            continue
        n = det_by_sid[sid]
        key = "det0" if n == 0 else ("det1" if n == 1 else "det2plus")
        groups[key].append({**p, "n_detour": n})

    out = {"source": args.passk, "pool": args.pool, "split": args.split,
           "n_missing_params": missing, "groups": {}}
    for g, items in groups.items():
        if not items:
            out["groups"][g] = {"n_problems": 0}
            continue
        curve = {str(k): round(sum(pass_at_k(p["n"], p["c"], k)
                                   for p in items) / len(items), 4)
                 for k in KS if k <= pk["k"]}
        out["groups"][g] = {
            "n_problems": len(items),
            "mean_c": round(sum(p["c"] for p in items) / len(items), 3),
            "pass_at_k": curve,
            "problems": [{"sample_id": p["sample_id"], "c": p["c"],
                          "n_detour": p["n_detour"]} for p in items],
        }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print(f"[strat] pool={args.pool} k={pk['k']} 缺参数 {missing} 题")
    print(f"{'组':10s} {'n':>3s} {'mean_c':>7s} {'pass@1':>8s} {'pass@8':>8s} {'pass@64':>8s}")
    for g in ["det0", "det1", "det2plus"]:
        d = out["groups"][g]
        if not d.get("n_problems"):
            print(f"{g:10s} {0:3d}   (无题)")
            continue
        c = d["pass_at_k"]
        print(f"{g:10s} {d['n_problems']:3d} {d['mean_c']:7.2f} "
              f"{c.get('1', 0):8.3f} {c.get('8', 0):8.3f} {c.get('64', c.get('32', 0)):8.3f}")
    print(f"[strat] saved {args.out}")


if __name__ == "__main__":
    main()
