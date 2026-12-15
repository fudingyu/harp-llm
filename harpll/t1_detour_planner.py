# -*- coding: utf-8 -*-
"""② 允许暂时增距的规划器（PREREG-detour-planner.md 的实现与 sweep）。

A* over T1Env 状态 (r,c,hs)，代价=步数，h=曼哈顿/via 下界（admissible）。
臂：P-oracle(bfs h，仅 sanity) / P-manh(题面 h，主臂) / P-wmatch(增距罚 δ) /
P-budget(长度上限 LBOUND+b 迭代)。对照=已签发的 gate+rollout 协议存档。

用法: python -m harpll.t1_detour_planner --data <pilot dir> --out out_detour
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import time
from collections import Counter

from .t1_value import T1Env, eval_actions

ACTIONS = ("U", "D", "L", "R")
DMAP = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def _h(env: T1Env, s, mode: str, cache: dict):
    """admissible 启发式。mode='manh' 用题面下界；'oracle' 用 bfs（仅 sanity/归因）。"""
    key = (s[0], s[1], s[2], mode)
    if key in cache:
        return cache[key]
    if mode == "oracle":
        v = env.bfs(s if s[2] else (s[0], s[1], False))
        # bfs 需要含 hs 的状态语义一致：直接对原状态跑
        v = env.bfs(s)
    else:
        r, c = s[0], s[1]
        gr, gc = env.goal
        direct = abs(r - gr) + abs(c - gc)
        if not env.gate:
            v = direct
        else:
            via = (abs(r - env.sw[0]) + abs(c - env.sw[1])
                   + abs(env.sw[0] - env.gc[0]) + abs(env.sw[1] - env.gc[1])
                   + abs(env.gc[0] - gr) + abs(env.gc[1] - gc))
            v = min(direct, via)
    cache[key] = v
    return v


def plan_astar(env: T1Env, mode="manh", w_penalty=0.0, max_len=None,
               max_expand=2_000_000):
    """A*。返回 (actions 或 None, 展开节点数)。

    w_penalty>0 时对"曼哈顿距离不减"的步加罚（只影响并列打破；h 仍 admissible，
    但 f=g+p+h 不再保证最短——所以该臂名义上是"罚分打破并列"，判分仍按精确最短）。
    max_len 限路径长度（P-budget 臂用；None 不限）。
    """
    s0 = env.init_state()
    cache = {}
    lb = env.min_answer_steps()
    counter = 0
    pq = [( _h(env, s0, mode, cache), 0.0, counter, s0, ())]  # (f, g, tie, state, path)
    best = {s0: 0}
    expanded = 0
    while pq:
        f, g, _, s, path = heapq.heappop(pq)
        if max_len is not None and len(path) > max_len:
            continue
        if env.is_goal(s) and len(path) >= lb:
            return list(path), expanded
        if expanded > max_expand:
            return None, expanded
        expanded += 1
        for a in env.legal(s):
            ns = env.step(s, a)
            ng = g + 1
            if max_len is not None and ng > max_len:
                continue
            # 增距罚：曼哈顿(题面 h 口径)不减则罚
            pen = 0.0
            if w_penalty > 0:
                h_now = _h(env, s, "manh", cache)
                h_new = _h(env, ns, "manh", cache)
                if h_new >= h_now:
                    pen = w_penalty
            nf = ng + pen + _h(env, ns, mode, cache)
            if ns in best and best[ns] <= ng:
                # 同状态更短已见；罚分臂允许重入（不同 path 代价不同），
                # 但为控规模：仅当罚分臂且 path 更短时重入
                if not (w_penalty > 0 and ng == best[ns]):
                    continue
            best[ns] = ng
            counter += 1
            heapq.heappush(pq, (nf, ng, counter, ns, path + (a,)))
    return None, expanded


def plan_budget(env: T1Env, budget: int):
    """P-budget：限长 LBOUND+budget 的 A*（h=manh）。budget=0 即纯最短下界贪心。"""
    lb = env.min_answer_steps()
    return plan_astar(env, mode="manh", max_len=lb + budget)


def load_frozen_t1(data_dir: str, split_role: str = "ood_len"):
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    return [r for r in recs if r["family"] == "T1"
            and r["split_role"] == split_role]


def len_bin(n: int) -> str:
    if n <= 16:
        return "15-16"
    if n <= 18:
        return "17-18"
    if n <= 21:
        return "19-21"
    return ">=22"


def gold_len(rec) -> int:
    return len(rec["answer"]["actions"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="harpll_cot_env/data/pilot_v2")
    ap.add_argument("--out", default="out/detour_planner")
    ap.add_argument("--splits", default="ood_len",
                    help="逗号分隔; ②b 全谱系=iid_val,iid_test,ood_comp,counterfactual,ood_style")
    ap.add_argument("--arms", default="P-manh",
                    help="②b 只需主臂; ood_len 剂量 sweep 用默认全部臂")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    all_results = {}
    for sp in args.splits.split(","):
        pool = load_frozen_t1(args.data, sp)
        print(f"[data] {sp}: {len(pool)} T1 recs", flush=True)
        all_results[sp] = _run_arms(pool, args, sp)
    with open(os.path.join(args.out, "detour_results.json"), "w",
              encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=1)


def _run_arms(pool, args, tag="ood_len"):
    arms = [
        ("P-manh", dict(mode="manh")),
        ("P-oracle", dict(mode="oracle")),
        ("P-wmatch0.5", dict(mode="manh", w_penalty=0.5)),
        ("P-b0", "budget0"), ("P-b2", "budget2"),
        ("P-b4", "budget4"), ("P-b8", "budget8"),
    ]
    if args.arms != "all":
        arms = [a for a in arms if a[0] in args.arms.split(",")]
    results = {}
    for name, spec in arms:
        t0 = time.time()
        rows = []
        for rec in pool:
            env = T1Env(rec["params"])
            if isinstance(spec, str) and spec.startswith("budget"):
                acts, exp = plan_budget(env, int(spec[6:]))
            else:
                acts, exp = plan_astar(env, **spec)
            ok = False
            if acts is not None:
                ok, _ = eval_actions(rec, acts)
            rows.append({"sid": rec["sample_id"], "ok": bool(ok),
                         "gold_len": gold_len(rec),
                         "plan_len": len(acts) if acts else None,
                         "expanded": exp})
        tot = sum(r["ok"] for r in rows)
        results[name] = {"rows": rows, "total_ok": tot, "n": len(rows),
                         "secs": round(time.time() - t0, 1)}
        # 长度分箱仅对 ood_len 有意义; 其他 split 记录总计即可
        if tag == "ood_len":
            bin_ok, bin_n = Counter(), Counter()
            for r in rows:
                b = len_bin(r["gold_len"])
                bin_n[b] += 1
                bin_ok[b] += int(r["ok"])
            results[name]["bins"] = {b: [bin_ok[b], bin_n[b]]
                                     for b in ("15-16", "17-18", "19-21", ">=22")}
            print(f"[{name}] ok {tot}/{len(rows)}  bins={results[name]['bins']}  "
                  f"({results[name]['secs']}s)", flush=True)
        else:
            print(f"[{name}] {tag}: ok {tot}/{len(rows)}  "
                  f"({results[name]['secs']}s)", flush=True)
    return results


if __name__ == "__main__":
    main()
