# -*- coding: utf-8 -*-
"""实验 10 预处理:把"各格到终点的真实距离表"烘焙进 views.nl。

表用数字网格写法(行主序,不可达写 #),实测比逐格文本便宜 3 倍:
  深带 test-time 最坏 2914 token ⇒ CTX 3072 足够。

不改推理代码:训练与评测都读 views.nl,因此格式天然一致。
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env


def dist_from_goal(env):
    from collections import deque
    s0 = env.init_state()
    seen = {s0}; dq = deque([s0]); legal = {}
    while dq:
        s = dq.popleft()
        legal[s] = [env.step(s, a) for a in env.legal(s)]
        for t in legal[s]:
            if t not in seen:
                seen.add(t); dq.append(t)
    radj = {}
    for s, ts in legal.items():
        for t in ts:
            radj.setdefault(t, []).append(s)
    D = {}
    dq = deque()
    for s in seen:
        if env.is_goal(s):
            D[s] = 0; dq.append(s)
    while dq:
        t = dq.popleft()
        for s in radj.get(t, []):
            if s not in D:
                D[s] = D[t] + 1; dq.append(s)
    return D


def table_text(env, D):
    rows = []
    for i in range(env.h):
        row = []
        for j in range(env.w):
            # 该格可能有 gate 的两个状态;取可达的最小距离
            vals = [v for s, v in D.items() if s[0] == i and s[1] == j]
            row.append(str(min(vals)) if vals else "#")
        rows.append(",".join(row))
    return "各格到终点的真实距离(按行,不可达为#):" + " / ".join(rows)


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
n = 0
with open(os.path.join(args.src, "samples.jsonl"), encoding="utf-8") as f, \
     open(os.path.join(args.out, "samples.jsonl"), "w", encoding="utf-8") as g:
    for line in f:
        r = json.loads(line)
        fam = r.get("family", r.get("struct_id", {}).get("family"))
        if fam == "T1":
            env = T1Env(r["params"])
            D = dist_from_goal(env)
            r["views"]["nl"] = r["views"]["nl"].rstrip() + "\n" + table_text(env, D)
            r["views"]["nl_table"] = "distance_grid_v1"
        g.write(json.dumps(r, ensure_ascii=False) + "\n")
        n += 1
print(f"[e10] {args.src} -> {args.out}  {n} 条")
