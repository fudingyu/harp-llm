# -*- coding: utf-8 -*-
"""E2 数据生成(本地 CPU): 搜索样轨迹 T1 + replay 缓冲 T2/T4
(PREREG v5 §10.4 冻结: ~1.5k 搜索行 + 0.8k replay, D-cur 教训防灾难性干扰)。

搜索轨迹构造(与 fmt=cot 步骤行逐字节同构):
  在最优路径的分支点, 先试一个"看似合理"的错误动作:
  - 撞墙/门未开: 位置不变, 标注 "→ 此路不通，回退"
  - 合法但死路/偏离最短(BFS 距离校验): 走后位置记账 + "回退到(r,c)"
  然后继续正确动作直至终点。答案区不变(verify 兼容)。
  错误动作只在"确实错"时插入: d(s')>None 且 d'(t')+预算 超出最优 ⇒ 排除仍最优的。

行契约(e2_sft 消费): 原 train 行字段 + "steps_override"(无尾换行) + "e2_role"。

用法: python -m harpll.gen_e2_data --data data/pilot_v8 --out e2_data
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import deque

from .t1_value import T1Env, ACTIONS, DMAP
from .o1_cot import cot_lines

A2C = {"U": "上", "D": "下", "L": "左", "R": "右"}


def dist_to_goal_all(env: T1Env):
    """多源反向 BFS(边权 1): 返回 ({state: 精确 dist-to-goal}, 前向邻接)。
    goal 态(忽略 hs)dist=0; BFS 层序保证距离精确(误判"仍最优"会污染数据)。"""
    s0 = env.init_state()
    fwd = {s0: []}
    q = deque([s0])
    while q:
        s = q.popleft()
        for a in env.legal(s):
            ns = env.step(s, a)
            fwd[s].append((a, ns))
            if ns not in fwd:
                fwd[ns] = []
                q.append(ns)
    rev = {s: [] for s in fwd}
    for s, edges in fwd.items():
        for a, ns in edges:
            rev[ns].append(s)
    dist = {s: 0 for s in fwd if env.is_goal(s)}
    rq = deque(dist.keys())
    while rq:
        ns = rq.popleft()
        for s in rev[ns]:
            if s not in dist:
                dist[s] = dist[ns] + 1
                rq.append(s)
    return dist, fwd


def search_trace(rec: dict, rng: random.Random, max_branch=2):
    """返回 (steps_override 或 "", meta)。meta: 分支数/失败类型。"""
    env = T1Env(rec["params"])
    gold = rec["answer"]["actions"]
    dist, fwd = dist_to_goal_all(env)
    n = len(gold)
    # 分支点位置: t=第 t 个动作之前(当前状态 s_{t-1}); 首点均匀, 可选第二点
    if n < 4:
        return "\n".join(cot_lines(rec)), {"branches": 0, "fails": {}}
    cand_ts = list(range(2, n - 1)) or [1]
    rng.shuffle(cand_ts)
    n_br = 1 + (1 if (n >= 12 and rng.random() < 0.5 and len(cand_ts) >= 2)
                else 0)
    br_ts = sorted(cand_ts[:n_br])
    lines = []
    s = env.init_state()
    fails = {"wall": 0, "gate": 0, "dead": 0, "offopt": 0}
    k = 0
    for t, a_t in enumerate(gold, 1):
        if t in br_ts:
            # 错误动作候选: 排除正确动作与"仍最优"的动作
            wrongs = []
            for a in ACTIONS:
                if a == a_t:
                    continue
                r, c, hs = s
                dr, dc = DMAP[a]
                nr, nc = r + dr, c + dc
                if not (0 <= nr < env.h and 0 <= nc < env.w):
                    wrongs.append((a, "wall", (r, c), None))
                elif (nr, nc) in env.obs:
                    wrongs.append((a, "wall", (r, c), None))
                elif env.gate and (nr, nc) == env.gc and not hs:
                    wrongs.append((a, "gate", (r, c), None))
                else:
                    ns = env.step(s, a)
                    d = dist.get(ns)
                    if d is None:
                        wrongs.append((a, "dead", (nr, nc), ns))
                    elif d + t > n:
                        wrongs.append((a, "offopt", (nr, nc), ns))
                    # else: 仍最优, 不插入
            if wrongs:
                a_w, kind, pos, ns = rng.choice(wrongs)
                k += 1
                if kind == "wall":
                    lines.append(f"第{k}步: {a_w}, 撞墙 → 此路不通，回退")
                elif kind == "gate":
                    lines.append(f"第{k}步: {a_w}, 门未开（未刷卡） → 此路不通，回退")
                elif kind == "dead":
                    lines.append(f"第{k}步: {a_w}, 走后位置=({pos[0]},{pos[1]}) "
                                 f"死路，到不了终点 → 回退到({s[0]},{s[1]})")
                else:
                    lines.append(f"第{k}步: {a_w}, 走后位置=({pos[0]},{pos[1]}) "
                                 f"偏离最短，剩余步数不够 → 回退到({s[0]},{s[1]})")
                fails[kind] += 1
        r, c, hs = s
        dr, dc = DMAP[a_t]
        nr, nc = r + dr, c + dc
        s = env.step(s, a_t)
        k += 1
        lines.append(f"第{k}步: {a_t}, 走后位置=({s[0]},{s[1]})")
    # 校验: 终点 + 行数一致
    assert env.is_goal(s), f"trace 未到终点: {rec['sample_id']}"
    assert k == len(lines) and k == n + sum(fails.values())
    return "\n".join(lines), {"branches": len(br_ts), "fails": fails}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--out", default="e2_data")
    ap.add_argument("--n-replay-per-family", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261123)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    train = [r for r in recs if r["split_role"] == "train"]
    t1 = [r for r in train if r["family"] == "T1"]
    t2 = [r for r in train if r["family"] == "T2"]
    t4 = [r for r in train if r["family"] == "T4"]
    print(f"[e2gen] train T1={len(t1)} T2={len(t2)} T4={len(t4)}", flush=True)

    out_rows, stats = [], {"search": 0, "replay": 0, "branches": 0,
                           "fails": {"wall": 0, "gate": 0, "dead": 0,
                                     "offopt": 0}}
    for i, r in enumerate(t1):
        so, meta = search_trace(r, rng)
        r2 = dict(r)
        r2["steps_override"] = so
        r2["e2_role"] = "search"
        out_rows.append(r2)
        stats["search"] += 1
        stats["branches"] += meta["branches"]
        for kk, vv in meta["fails"].items():
            stats["fails"][kk] += vv
        if (i + 1) % 300 == 0:
            print(f"[e2gen] search {i+1}/{len(t1)}", flush=True)
    for fam, pool in (("T2", t2), ("T4", t4)):
        idx = list(range(len(pool)))
        rng.shuffle(idx)
        for j in idx[:args.n_replay_per_family]:
            r = pool[j]
            lines = cot_lines(r)
            r2 = dict(r)
            r2["steps_override"] = "\n".join(lines) if lines else ""
            r2["e2_role"] = "replay"
            out_rows.append(r2)
            stats["replay"] += 1
    rng.shuffle(out_rows)

    # 校验: 每个 replay 行的 steps_override 与 cot_lines 一致; search 行由构造保证
    n_unreach = sum(1 for r in out_rows if not r["steps_override"])
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[e2gen] 写出 {len(out_rows)} 行 "
          f"(search={stats['search']} replay={stats['replay']} "
          f"无轨迹={n_unreach})", flush=True)
    print(f"[e2gen] 分支总数={stats['branches']} 失败类型={stats['fails']}",
          flush=True)
    with open(os.path.join(args.out, "gen_stats.json"), "w",
              encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print("[e2gen] E2_DATA_READY", flush=True)


if __name__ == "__main__":
    main()
