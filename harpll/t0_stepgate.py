# -*- coding: utf-8 -*-
"""T0+T1(2026-11-25):步级策略诊断 + BFS/曼哈顿门控对比。

对 ood_len∩T1(50 题),沿三种解码各走一遍:
  greedy: 每步模型 top-1(无门控)
  bfs   : 每步只在"BFS 距离严格减 1"的动作集内取模型最大
  manh  : 每步只在"曼哈顿距离严格减小"的动作集内取模型最大(协议近似)

同时记录 greedy 每步:
  top-1 是否属于 BFS 保距集、保距集概率质量、熵、相对位置。
判读:
  - top-1 保距率早段高/后段掉 => 误差累积;全程低 => 策略弱/容量。
  - bfs 成功率 ≥0.88 => 教师够好,进入 T2 蒸馏。

用法(VPS):
  python -m harpll.t0_stepgate --seed 20261113 --out out_t0/t0_s13.json
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

from .t1_value import T1Env, load_model, load_tok, _a_ids, model_action_probs


def entropy(p):
    return -sum(v * math.log(v + 1e-12) for v in p.values() if v > 0)


def manh(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def run_cond(m, tok, rec, aid, mode, max_steps=100):
    env = T1Env(rec["params"])
    s = env.init_state()
    topt = env.bfs(s)
    path, stats = [], []  # path: [(action, state)]
    if topt is None:
        return {"ok": 0, "T": None, "path": [], "stats": [],
                "why": "unreachable"}
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= topt:
            break
        legal = env.legal(s)
        if not legal:
            break
        dcur = env.bfs(s)
        opt = [a for a in legal if env.bfs(env.step(s, a)) == dcur - 1] \
            if dcur is not None else []
        p = model_action_probs(m, tok, rec, path, "cuda", aid)
        top = max(legal, key=lambda a: p[a])
        stats.append({
            "step": len(path) + 1, "T": topt, "top": top,
            "opt": int(top in opt),
            "mass": round(sum(p[a] for a in opt), 4),
            "ent": round(entropy({a: p[a] for a in legal}), 4),
            "rel": round((len(path) + 1) / max(topt, 1), 3),
        })
        if mode == "greedy":
            cand = legal
        elif mode == "bfs":
            cand = opt if opt else legal
        elif mode == "manh":
            cur = manh(env, s)
            cand = [a for a in legal if manh(env, env.step(s, a)) < cur] \
                or legal
        else:
            raise KeyError(mode)
        a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        path.append((a, s))
    ok = int(env.is_goal(s) and len(path) == topt)
    return {"ok": ok, "T": topt, "path": [a for a, _ in path],
            "stats": stats, "why": "ok"}


def tercile(rel):
    return "early" if rel <= 1 / 3 else ("mid" if rel <= 2 / 3 else "late")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--root", default="out_v8")
    ap.add_argument("--split", default="ood_len")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs
            if r["split_role"] == args.split and r["family"] == "T1"]
    if args.limit:
        pool = pool[:args.limit]
    print(f"[t0] seed={args.seed} pool={len(pool)}", flush=True)

    m = load_model(args.root, args.seed, "F0", "cuda")
    tok = load_tok()
    aid = _a_ids(tok)
    per = []
    for i, r in enumerate(pool):
        row = {"sample_id": r["sample_id"], "gate": bool(r["params"].get("gate"))}
        for mode in ("greedy", "bfs", "manh"):
            row[mode] = run_cond(m, tok, r, aid, mode)
        per.append(row)
        print(f"[t0] {i+1}/{len(pool)} {r['sample_id']} "
              f"g={row['greedy']['ok']} bfs={row['bfs']['ok']} "
              f"manh={row['manh']['ok']}", flush=True)

    def rate(mode):
        return round(sum(x[mode]["ok"] for x in per) / len(per), 4)

    # T0 stats from greedy path
    groups = {"all": [], "early": [], "mid": [], "late": []}
    masses, ents = [], []
    for x in per:
        for st in x["greedy"]["stats"]:
            groups["all"].append(st["opt"])
            groups[tercile(st["rel"])].append(st["opt"])
            masses.append(st["mass"])
            ents.append(st["ent"])
    def mrate(v): return round(sum(v) / len(v), 4) if v else None
    out = {
        "seed": args.seed, "n_problems": len(per),
        "success": {"greedy": rate("greedy"), "bfs": rate("bfs"),
                    "manh": rate("manh")},
        "t0": {
            "n_steps": len(groups["all"]),
            "top1_opt_rate": mrate(groups["all"]),
            "top1_opt_early": mrate(groups["early"]),
            "top1_opt_mid": mrate(groups["mid"]),
            "top1_opt_late": mrate(groups["late"]),
            "mean_mass_opt": round(sum(masses) / len(masses), 4),
            "mean_entropy": round(sum(ents) / len(ents), 4),
        },
        "problems": per,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[t0] == seed{args.seed} success={out['success']} t0={out['t0']}",
          flush=True)


if __name__ == "__main__":
    main()
