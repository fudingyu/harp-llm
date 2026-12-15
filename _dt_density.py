# -*- coding: utf-8 -*-
"""深陷阱题密度统计(纯符号,零模型)。

用途:决定"造题"是不是杠杆。若训练集里深陷阱题本来就很多,说明模型见过但学不会
⇒ 造更多同类题没用,该换机制(如显式课程/结构化监督)。
若训练集里几乎没有,则"覆盖缺口"成立 ⇒ 造题是合理干预。

定义(与第二意见 §15 一致):
  沿 gold 路径逐状态检查,存在状态 s 使
    - D 合法且让曼哈顿距离下降
    - D 的落点不在最短路上(D[t] != D[s]-1)
    - R 合法、曼哈顿递减、且在最短路上(D[t] == D[s]-1)
    - 深度 1 + L(D的落点) >= 9,L(s)=从 s 沿严格曼哈顿递减最多还能走几步(max)
  则该题"最短路径经过深陷阱"。

用法(在 /root/harpll_cot_env 下):
  python _dt_density.py data/mix_M50 data/pilot_v8 data/ood_len2 data/ood_len3 ...
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")
from harpll.t1_value import T1Env


def manh(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def dist_to_goal(env):
    from collections import deque
    s0 = env.init_state()
    seen = {s0}; adj = {s0: []}; dq = deque([s0])
    while dq:
        s = dq.popleft()
        for a in env.legal(s):
            t = env.step(s, a)
            adj[s].append(t)
            if t not in seen:
                seen.add(t); adj[t] = []; dq.append(t)
    radj = collections.defaultdict(list)
    for s, ts in adj.items():
        for t in ts:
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
    return D


def md_len(env):
    memo = {}
    def L(s):
        if s in memo:
            return memo[s]
        m0 = manh(env, s)
        best = 0
        for a in env.legal(s):
            t = env.step(s, a)
            if manh(env, t) < m0:
                v = 1 + L(t)
                if v > best:
                    best = v
        memo[s] = best
        return best
    return L


def count_deep(rec):
    env = T1Env(rec["params"])
    D = dist_to_goal(env); L = md_len(env)
    s = env.init_state()
    hits = 0
    acts = rec["answer"]["actions"]
    for a in acts:
        m0 = manh(env, s)
        md = {x: env.step(s, x) for x in env.legal(s) if manh(env, env.step(s, x)) < m0}
        if ("D" in md and D.get(md["D"], 10**9) != D[s] - 1 and "R" in md
                and D.get(md["R"], 10**9) == D[s] - 1
                and 1 + L(md["D"]) >= 9):
            hits += 1
        s = env.step(s, a)
    return hits


for d in sys.argv[1:]:
    p = os.path.join(d, "samples.jsonl")
    if not os.path.isfile(p):
        print(f"[{d}] MISSING")
        continue
    recs = [json.loads(l) for l in open(p, encoding="utf-8")]
    pool = [r for r in recs if r.get("family", r.get("struct_id", {}).get("family")) == "T1"]
    roles = collections.Counter(r.get("split_role") for r in pool)
    by_role = collections.defaultdict(lambda: [0, 0])
    tm = collections.defaultdict(lambda: [0, 0])
    topt = []
    for r in pool:
        h = count_deep(r)
        role = r.get("split_role")
        by_role[role][0] += 1
        by_role[role][1] += int(h > 0)
        if role == "train":
            t = r["template_id"].split("-")[-2]
            tm[t][0] += 1; tm[t][1] += int(h > 0)
            topt.append(r["answer"]["optimal_len"])
    print(f"\n=== {d}  n={len(pool)}  roles={dict(roles)}")
    for role, (n, k) in sorted(by_role.items(), key=lambda kv: str(kv[0])):
        print(f"    {str(role):8s} {k}/{n} = {k/max(n,1):.1%} 含深陷阱")
    if tm:
        print("    train 按模板: " + "  ".join(
            f"{t} {v[1]}/{v[0]}={v[1]/max(v[0],1):.1%}" for t, v in sorted(tm.items())))
        if topt:
            print(f"    train topt: min={min(topt)} max={max(topt)}"
                  f" mean={sum(topt)/len(topt):.1f}")
