# -*- coding: utf-8 -*-
"""D/R 岔路口的偏好探针:模型在"D 正确、R 也可走"时的选择。

用途:验证 S13-DT 的机制假设——
  治疗臂在深陷阱上 p(D) 从 0.79 降到 0.42(次判据达标),
  但深带非深陷阱题从 66% 掉到 47%,走廊非深陷阱 7/10 → 0/10。
  逐题诊断显示 7/10 的首错是"选了 R 而 D 正确"。
  ⇒ 假设:治疗臂把 D→R 的偏好**整体翻转**,而不只是学会识别陷阱。

定义(纯题面):
  在 gold 路径的每个状态 s 上,若
    - D 合法且让曼哈顿距离下降,且 D 的落点就在最短路上(D[t]==D[s]-1)  ← D 正确
    - R 合法且也让曼哈顿距离下降                                     ← R 也可走
  则记一次"D/R 正当岔口"。读模型在该状态给 D 的概率。

输出:每个模型在正当岔口上 argmax=D 的比例、平均 p(D)。
对照:深陷阱状态上 argmax=R 的比例(应相反)。

用法(VPS):
  python _dr_probe.py --root out_m50r/R --tag m50r
  python _dr_probe.py --root out_dt/T   --tag dtT
"""
import argparse, json, os, sys, collections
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


ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int, default=20261113)
ap.add_argument("--cond", default="F0")
ap.add_argument("--device", default="cuda")
ap.add_argument("--data", default="data/ood_len3")
ap.add_argument("--split", default="ood_len3")
args = ap.parse_args()

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, args.seed, args.cond, args.device); m.eval()

recs = [json.loads(l) for l in open(args.data + "/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == args.split and r.get("family") == "T1"]

n = 0; nD = 0; sD = 0.0
by_t = collections.defaultdict(lambda: [0, 0])
for r in pool:
    env = T1Env(r["params"]); D = dist_to_goal(env)
    s = env.init_state(); path = []
    for a in r["answer"]["actions"]:
        m0 = manh(env, s)
        md = {x: env.step(s, x) for x in env.legal(s)
              if manh(env, env.step(s, x)) < m0}
        if ("D" in md and "R" in md
                and D.get(md["D"], 10**9) == D[s] - 1):
            p = model_action_probs(m, tok, r, path, args.device, aid)
            n += 1; sD += p["D"]
            if max(p, key=lambda x: p[x]) == "D":
                nD += 1
            t = r["template_id"].split("-")[-2]
            by_t[t][0] += 1; by_t[t][1] += int(max(p, key=lambda x: p[x]) == "D")
        path.append((a, env.step(s, a)))
        s = env.step(s, a)

print(f"[drprobe:{args.tag}] 正当 D/R 岔口 {n} 个")
print(f"  argmax=D 的比例 {nD}/{n} = {nD/max(n,1):.3f}")
print(f"  平均 p(D) = {sD/max(n,1):.3f}")
print("  按模板: " + "  ".join(f"{k} {v[1]}/{v[0]}" for k, v in sorted(by_t.items())))
