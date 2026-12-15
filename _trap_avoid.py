# -*- coding: utf-8 -*-
"""验证第二意见的新断言:深带 18 道"深陷阱题"里,存在"不碰陷阱的最短路"的有几道?

定义澄清(重要):
  深陷阱状态 s = D 合法且曼哈顿递减、但 D 的落点不在最短路上(D[t] != D[s]-1),
                 且深度 1+L(t)>=9,且 R 合法且递减且在最短路上。
  **任何最短路径都不可能"走"D 那条支路**(因为落点不在最短路上)——
  所以"经过深陷阱"只能理解为"**经过那个岔口状态 s**"。
  本脚本按这个理解统计:一条最短路径若访问过某个深陷阱岔口状态,记为"经过陷阱"。

计数方法(精确 DP,不用抽样):
  cnt_start[s] = 从起点到 s 的最短路条数
  cnt_goal[s]  = 从 s 到终点的最短路条数
  total        = cnt_start[goal]
  经过陷阱的条数 = total - (把陷阱岔口状态从图里删掉后的最短路径条数)

用法(VPS 或本地):
  python _trap_avoid.py
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from harpll.t1_value import T1Env
except Exception:
    sys.path.insert(0, "/root/harpll_cot_env")
    from harpll.t1_value import T1Env


def manh(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def build(env):
    """返回 (states, legal_map, D)。"""
    from collections import deque
    s0 = env.init_state()
    seen = {s0}; dq = deque([s0])
    while dq:
        s = dq.popleft()
        for a in env.legal(s):
            t = env.step(s, a)
            if t not in seen:
                seen.add(t); dq.append(t)
    radj = collections.defaultdict(list)
    legal = {}
    for s in seen:
        legal[s] = [(a, env.step(s, a)) for a in env.legal(s)]
        for a, t in legal[s]:
            radj[t].append(s)
    D = {}
    dq = deque()
    for s in seen:
        if env.is_goal(s):
            D[s] = 0; dq.append(s)
    while dq:
        t = dq.popleft()
        for s in radj[t]:
            if s not in D:
                D[s] = D[t] + 1; dq.append(s)
    return seen, legal, D


def md_len(env):
    memo = {}
    def L(s):
        if s in memo:
            return memo[s]
        m0 = manh(env, s); best = 0
        for a in env.legal(s):
            t = env.step(s, a)
            if manh(env, t) < m0:
                v = 1 + L(t)
                if v > best:
                    best = v
        memo[s] = best
        return best
    return L


def trap_junctions(env, D, L):
    """沿 gold 路径找深陷阱岔口状态(集合)。"""
    s = env.init_state(); out = set()
    for a in env.answer_actions:
        m0 = manh(env, s)
        md = {x: env.step(s, x) for x in env.legal(s)
              if manh(env, env.step(s, x)) < m0}
        if ("D" in md and D.get(md["D"], 10**9) != D[s] - 1 and "R" in md
                and D.get(md["R"], 10**9) == D[s] - 1 and 1 + L(md["D"]) >= 9):
            out.add(s)
        s = env.step(s, a)
    return out


def count_paths(env, legal, D, s0, banned=frozenset()):
    """最短路径条数(只走 D[t]==D[s]-1 的边),可屏蔽 banned 状态。"""
    if s0 in banned:
        return 0
    goal = None
    order = sorted([s for s in legal if s in D], key=lambda s: -D[s])
    cnt = {s: 0 for s in order}
    cnt[s0] = 1
    for s in order:
        if cnt[s] == 0:
            continue
        for a, t in legal[s]:
            if t in banned:
                continue
            if D.get(t, -1) == D[s] - 1:
                cnt[t] = cnt.get(t, 0) + cnt[s]
    return sum(cnt[s] for s in legal if D.get(s) == 0 and s not in banned)


for ddir, split in (("data/ood_len3", "ood_len3"),):
    recs = [json.loads(l) for l in open(os.path.join(ddir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split
            and r.get("family", r.get("struct_id", {}).get("family")) == "T1"]
    print(f"{'sid':16s} {'tmpl':9s} {'总最短路':>14s} {'经过陷阱':>14s} {'占比':>8s} {'可避开?':>8s}")
    n_avoid = 0; n_tot = 0
    for r in pool:
        env = T1Env(r["params"]); env.answer_actions = r["answer"]["actions"]
        seen, legal, D = build(env); L = md_len(env)
        J = trap_junctions(env, D, L)
        if not J:
            continue
        n_tot += 1
        s0 = env.init_state()
        total = count_paths(env, legal, D, s0)
        safe = count_paths(env, legal, D, s0, banned=J)
        frac = (total - safe) / total if total else 0
        ok = safe > 0
        n_avoid += int(ok)
        print(f"{r['sample_id']:16s} {r['template_id'].split('-')[-2]:9s} "
              f"{total:>14d} {total-safe:>14d} {frac:>7.2%} {'是' if ok else '否':>8s}")
    print(f"\n深陷阱题 {n_tot} 道,其中存在「不碰陷阱的最短路」{n_avoid} 道")
