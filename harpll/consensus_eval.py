# -*- coding: utf-8 -*-
"""H1 离线评分:无验证器共识选择方法(选择不用 BFS;BFS 只用于评分)。

方法:
  M1 SC-cluster   动作序列众数
  M2 SC-minlen    到达陈述目标格的轨迹中取最短
  M3 SC-stepmaj   位置多数合成(合成序列非法即败)

用法(VPS 或本地,纯 CPU):
  python -m harpll.consensus_eval --pool out_h/pool_ood_len.json --out out_h/cons_oodlen.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from .t1_value import T1Env, ACTIONS


def sim(rec_params, actions, topt):
    """模拟动作序列;返回 (reached, len, legal_break)。"""
    env = T1Env(rec_params)
    s = env.init_state()
    for i, a in enumerate(actions):
        if a not in env.legal(s):
            return 0, i, 1
        s = env.step(s, a)
    return int(env.is_goal(s)), len(actions), 0


def sc_cluster(trajs, n):
    seqs = [tuple(t["actions"]) for t in trajs[:n]]
    if not seqs:
        return None
    return list(Counter(seqs).most_common(1)[0][0])


def sc_minlen(trajs, n):
    reached = [t["actions"] for t in trajs[:n] if t["reached"]]
    if not reached:
        return None
    return min(reached, key=len)


def sc_stepmaj(trajs, n, topt):
    acts = [t["actions"] for t in trajs[:n]]
    out = []
    for t in range(topt + 8):
        c = Counter(a for seq in acts if len(seq) > t for a in [seq[t]])
        if not c:
            break
        out.append(c.most_common(1)[0][0])
        if len(out) > topt + 8:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--data", default="data/pilot_v8",
                    help="仅当 pool 无 params 时用于取题面;评分不需 BFS")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = json.load(open(args.pool, encoding="utf-8"))
    split = d.get("split", "")
    rows = d["rows"]
    recs = {}
    if split == "ood_len":
        data = "data/pilot_v8"
    elif split == "ood_len2":
        data = "data/ood_len2"
    else:
        data = "data/ood_len3"
    for line in open(os.path.join(data, "samples.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        recs[r["sample_id"]] = r

    methods = ("cluster", "minlen", "stepmaj")
    ns = (8, 16, 32, 64)
    res = {m: {n: [0, 0] for n in ns} for m in methods}
    cluster_stats = []
    for row in rows:
        if row["topt"] is None:
            for m in methods:
                for n in ns:
                    res[m][n][1] += 1
            continue
        rec = recs[row["sample_id"]]
        trajs = row["trajs"]
        topt = row["topt"]
        picks = {}
        for n in ns:
            p = sc_cluster(trajs, n)
            if p is not None:
                picks[("cluster", n)] = p
            p = sc_minlen(trajs, n)
            if p is not None:
                picks[("minlen", n)] = p
            p = sc_stepmaj(trajs, n, topt)
            if p is not None:
                picks[("stepmaj", n)] = p
        # 簇分布记录(N=64)
        seqs = [tuple(t["actions"]) for t in trajs[:64]]
        if seqs:
            mc = Counter(seqs).most_common(1)[0][1]
            cluster_stats.append(mc / len(seqs))
        for (m, n), p in picks.items():
            reached, L, ill = sim(rec["params"], p, topt)
            ok = int(reached and L == topt and not ill)
            res[m][n][0] += ok
            res[m][n][1] += 1

    out = {"pool": args.pool, "split": split,
           "table": {m: {str(n): {"ok": res[m][n][0], "n": res[m][n][1],
                                  "rate": round(res[m][n][0] / max(res[m][n][1], 1), 4)}
                         for n in ns} for m in methods},
           "cluster_top_mean": round(sum(cluster_stats) / max(len(cluster_stats), 1), 4)}
    print(f"[cons] {split}:")
    for m in methods:
        print(" ", m, {n: out["table"][m][str(n)]["rate"] for n in ns})
    print("  cluster_top_mean(N=64):", out["cluster_top_mean"])
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[cons] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
