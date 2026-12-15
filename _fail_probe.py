# -*- coding: utf-8 -*-
"""诊断:在治疗臂(T)深带走廊失败的首错状态上,三个模型各自给什么概率。

目的:区分两种解释
  (a) 模型在真正的 D/R 二选一处选了 R(偏好翻转)
  (b) 模型在"D 是唯一降距动作"的状态上走了不降距的 R(完全无视信号)
因为在 (b) 下 R 不在 md 集合里,与 (a) 是不同病症。

用法(VPS):
  python _fail_probe.py
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")
import torch
from harpll.t1_value import load_model, load_tok, _a_ids, model_action_probs, T1Env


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


def first_bad(env, D, states):
    for i, s in enumerate(states):
        if D.get(s, 10**9) != D[env.init_state()] - i:
            return i
    return None


REPO = "/root/harpll_cot_env"
recs = [json.loads(l) for l in open(REPO + "/data/ood_len3/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len3" and r.get("family") == "T1"]

# 用 T 的轨迹定位首错状态
tjT = json.load(open(REPO + "/out_calib/s12_dtT_deep_traj.json", encoding="utf-8"))
cases = []
for r in pool:
    if "corridor" not in r["template_id"]:
        continue
    env = T1Env(r["params"]); D = dist_to_goal(env)
    # 只要"非深陷阱"的走廊题
    s = env.init_state(); has = False
    for a in r["answer"]["actions"]:
        m0 = manh(env, s)
        md = {x: env.step(s, x) for x in env.legal(s)
              if manh(env, env.step(s, x)) < m0}
        if "D" in md and D.get(md["D"], 10**9) != D[s] - 1:
            has = True
        s = env.step(s, a)
    if has:
        continue
    pairs = tjT[r["sample_id"]]["free"]
    states = [tuple(x[0]) for x in pairs]
    acts = [x[1] for x in pairs]
    fb = first_bad(env, D, states)
    if fb is None:
        continue
    ok = len(states) - 1 == D[env.init_state()] and env.is_goal(states[-1])
    if ok:
        continue
    cases.append((r, env, D, fb, acts, states))

print(f"T 深带走廊非深陷阱失败 {len(cases)} 题")

tok = load_tok(); aid = _a_ids(tok)
models = []
for root, tag in (("out_m50r/R", "M50r"), ("out_dt/T", "T")):
    m = load_model(root, 20261113, "F0", "cuda"); m.eval()
    models.append((tag, m))

rows = []
for (r, env, D, fb, acts, states) in cases:
    s = states[fb - 1]
    m0 = manh(env, s)
    legal = env.legal(s)
    md = {x: env.step(s, x) for x in legal if manh(env, env.step(s, x)) < m0}
    path = list(zip(acts[:fb - 1], states[1:fb]))
    line = {"sid": r["sample_id"], "step": fb, "took": acts[fb - 1],
            "n_md": len(md), "md_set": "".join(sorted(md)),
            "D_correct": int("D" in md and D.get(md["D"], 10**9) == D[s] - 1)}
    for tag, m in models:
        p = model_action_probs(m, tok, r, path, "cuda", aid)
        line[tag + "_argmax"] = max(p, key=lambda x: p[x])
        line[tag + "_pD"] = round(p["D"], 3)
        line[tag + "_pR"] = round(p["R"], 3)
    rows.append(line)
    print(json.dumps(line, ensure_ascii=False))

print("\n=== 汇总")
for tag, _ in models:
    nd = sum(1 for x in rows if x[tag + "_argmax"] == "D")
    print(f"  {tag}: 在这些状态上 argmax=D 的 {nd}/{len(rows)}")
ndc = sum(1 for x in rows if x["D_correct"])
print(f"  其中 D 是正确动作的状态 {ndc}/{len(rows)}")
print(f"  其中 R 属于降距动作的状态 "
      f"{sum(1 for x in rows if 'R' in x['md_set'])}/{len(rows)}")
