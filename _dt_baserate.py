# -*- coding: utf-8 -*-
"""训练语料里「长 D 支路」中陷阱的比例(基率)。

为什么需要它:
  T 臂学成了「D 支路很长 ⇒ 别走 D」。若训练语料里"长 D 支路"绝大多数是正当的
  (低陷阱率),则模型有充足负例却仍学错 ⇒ 问题不在配比,而在"深度"这个特征本身
  对 0.8B 模型就是它能抓到的唯一线索(真正特征需要前瞻)。
  这会改变下一步的性质。

定义:
  沿 gold 路径逐状态,若
    - D 合法且曼哈顿递减
    - 深度 1+L(D落点) >= 9   (L = max 递减步数,与第二意见一致)
  记一次"长 D 支路"暴露;若其中 D 的落点不在最短路上(D[t] != D[s]-1)记为陷阱。

输出:各语料的 暴露数 / 陷阱数 / 陷阱率。

用法(VPS):
  python _dt_baserate.py data/mix_M50 data/mix_DT data/mix_DC data/ood_len3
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


for d in sys.argv[1:]:
    p = os.path.join(d, "samples.jsonl")
    if not os.path.isfile(p):
        print(f"[{d}] MISSING"); continue
    recs = [json.loads(l) for l in open(p, encoding="utf-8")]
    pool = [r for r in recs if r.get("split_role") == "train"
            and r.get("family", r.get("struct_id", {}).get("family")) == "T1"]
    if not pool:
        pool = [r for r in recs
                if r.get("family", r.get("struct_id", {}).get("family")) == "T1"]
    expo = bait = 0
    per_t = collections.defaultdict(lambda: [0, 0])
    for r in pool:
        env = T1Env(r["params"]); D = dist_to_goal(env); L = md_len(env)
        s = env.init_state(); t = r["template_id"].split("-")[-2]
        for a in r.get("answer", {}).get("actions", []):
            m0 = manh(env, s)
            md = {x: env.step(s, x) for x in env.legal(s)
                  if manh(env, env.step(s, x)) < m0}
            if "D" in md and 1 + L(md["D"]) >= 9:
                expo += 1; per_t[t][0] += 1
                if D.get(md["D"], 10**9) != D[s] - 1:
                    bait += 1; per_t[t][1] += 1
            s = env.step(s, a)
    print(f"\n=== {d}  train={len(pool)}")
    print(f"    长D支路暴露 {expo}, 其中陷阱 {bait} = {bait/max(expo,1):.1%}")
    print("    按模板: " + "  ".join(
        f"{k} {v[1]}/{v[0]}={v[1]/max(v[0],1):.1%}" for k, v in sorted(per_t.items())))
