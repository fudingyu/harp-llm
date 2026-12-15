# -*- coding: utf-8 -*-
"""K0:失败模式分析(纯 CPU,零 GPU)。

用已有采样池(out_i / out_h 的 pool_*.json)把失败轨迹分类,回答三个问题:
  1. 深带"半区"(从未到达)的失败是哪一类?
  2. 有多少失败轨迹包含"重复访问格"(no-revisit 能救的上界)?
  3. 未到达轨迹离目标有多远(能力 vs 绕路)?

分类(互斥,优先序):
  ok            到达且 len == topt
  over_len      到达但 len > topt            → minlen 可救
  loop_unreach  未到达,但出现重复访问格      → no-revisit 可能救
  dead_end      未到达,终点无合法动作        → 需能力
  exhausted     未到达,步数用完(topt+8)     → 需能力
  wander        未到达,其他                  → 需能力

用法(CPU 即可,VPS 无显卡开机):
  python -m harpll.failure_modes --pool out_h/pool_ood_len3.json \
      --data data/ood_len3 --out out_k/fm_oodlen3_h.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

from .t1_value import T1Env


def manh(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def replay(env, topt, actions, budget):
    """重放一条轨迹,返回 (kind, n_steps, final_manh, first_repeat_at)。"""
    s = env.init_state()
    visited = {s}
    loop_at = None
    n = 0
    for a in actions:
        legal = env.legal(s)
        if a not in legal:
            # 非法动作(理论上不应出现,rollout 已 mask)
            return "illegal", n, manh(env, s), loop_at
        s = env.step(s, a)
        n += 1
        if s in visited and loop_at is None:
            loop_at = n
        visited.add(s)
        if env.is_goal(s):
            break
    reached = int(env.is_goal(s))
    if reached:
        return ("ok" if n == topt else "over_len"), n, 0, loop_at
    if loop_at is not None:
        return "loop_unreach", n, manh(env, s), loop_at
    if not env.legal(s):
        return "dead_end", n, manh(env, s), None
    if n >= budget:
        return "exhausted", n, manh(env, s), None
    return "wander", n, manh(env, s), None


def coverage_has_path(env, topt, trajs):
    """所有轨迹访问过的格子的并集,在并集诱导子图上能否从起点连通到目标。

    只走"模型实际走过"的格子(必合法),因此这是"模型探索覆盖是否包含通路"
    的判据:True => 通路在视野内(选择/去环问题);False => 探索范围不够(能力问题)。
    """
    from collections import deque
    cells = set()
    for tr in trajs:
        s = env.init_state()
        cells.add((s[0], s[1]))
        for a in tr["actions"]:
            if a not in env.legal(s):
                break
            s = env.step(s, a)
            cells.add((s[0], s[1]))
            if env.is_goal(s):
                break
    s0 = env.init_state()
    start = (s0[0], s0[1])
    goal = (env.goal[0], env.goal[1])
    if start not in cells:
        cells.add(start)
    seen = {start}
    q = deque([start])
    D = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            return True, len(cells)
        for dr, dc in D.values():
            nr, nc = r + dr, c + dc
            if (nr, nc) in cells and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return False, len(cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pool = json.load(open(args.pool, encoding="utf-8"))
    split = pool.get("split", "")
    recs = {}
    for line in open(os.path.join(args.data, "samples.jsonl"),
                     encoding="utf-8"):
        r = json.loads(line)
        recs[r["sample_id"]] = r

    all_kinds = Counter()
    per_problem = []
    best_kind = Counter()          # 每题"最短到达"或"最接近"那条的类别
    unreach_manh = []              # 未到达轨迹的最终曼哈顿距离
    loop_stats = {"n_unreach": 0, "n_loop": 0}
    first_repeat = []

    for row in pool["rows"]:
        topt = row.get("topt")
        rec = recs.get(row["sample_id"])
        if topt is None or rec is None:
            continue
        env = T1Env(rec["params"])
        budget = topt + 8
        cnt = Counter()
        best = None                # (ok 优先, 其次 manh 小)
        for tr in row["trajs"]:
            kind, n, m, loop_at = replay(env, topt, tr["actions"], budget)
            cnt[kind] += 1
            all_kinds[kind] += 1
            if not kind.startswith("ok") and kind != "over_len":
                unreach_manh.append(m)
                loop_stats["n_unreach"] += 1
                if loop_at is not None:
                    loop_stats["n_loop"] += 1
                    first_repeat.append(loop_at)
            if kind == "ok":
                best = ("ok", 0)
            elif kind == "over_len" and (best is None or best[0] != "ok"):
                if best is None or m < best[1]:
                    best = ("over_len", 0)
            elif best is None:
                best = (kind, m)
            elif best[0] not in ("ok", "over_len") and m < best[1]:
                best = (kind, m)
        n_ok = cnt.get("ok", 0)
        n_over = cnt.get("over_len", 0)
        reach_any = n_ok + n_over
        best_kind[best[0] if best else "none"] += 1
        has_path, n_cells = coverage_has_path(env, topt, row["trajs"])
        per_problem.append({
            "cov_has_path": int(has_path), "cov_cells": n_cells,
            "sample_id": row["sample_id"], "topt": topt,
            "n_trajs": len(row["trajs"]),
            "n_ok": n_ok, "n_over": n_over, "reach_any": reach_any,
            "kinds": dict(cnt), "best": best[0] if best else "none",
            "best_manh": best[1] if best else None,
        })

    n_traj = sum(all_kinds.values())
    out = {
        "pool": args.pool, "split": split,
        "n_problems": len(per_problem), "n_trajs": n_traj,
        "kinds": {k: {"n": v, "rate": round(v / max(n_traj, 1), 4)}
                  for k, v in all_kinds.most_common()},
        "problem_best": dict(best_kind),
        "unreach": {
            "n": loop_stats["n_unreach"],
            "n_with_loop": loop_stats["n_loop"],
            "loop_rate": round(loop_stats["n_loop"]
                               / max(loop_stats["n_unreach"], 1), 4),
            "mean_manh": round(sum(unreach_manh) / max(len(unreach_manh), 1), 2),
        },
        "first_repeat_hist": dict(sorted(Counter(first_repeat).items())),
        "coverage": {
            "n_prob": len(per_problem),
            "n_has_path": sum(p["cov_has_path"] for p in per_problem),
            "n_no_success_has_path": sum(
                p["cov_has_path"] for p in per_problem
                if p["reach_any"] == 0),
            "n_no_success": sum(1 for p in per_problem if p["reach_any"] == 0),
            "mean_cells": round(sum(p["cov_cells"] for p in per_problem)
                                / max(len(per_problem), 1), 1),
        },
        "problems_no_success": [p for p in per_problem if p["reach_any"] == 0],
        "per_problem": per_problem,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print(f"[fm] {split} n_prob={len(per_problem)} n_traj={n_traj}")
    print(f"[fm] kinds: {out['kinds']}")
    print(f"[fm] problem_best: {out['problem_best']}")
    print(f"[fm] unreach: {out['unreach']}")
    print(f"[fm] 从未成功的题数: {len(out['problems_no_success'])}")
    print(f"[fm] coverage: {out['coverage']}")
    print(f"[fm] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
