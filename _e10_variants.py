# -*- coding: utf-8 -*-
"""给第二意见的探针加两个变体,把"表被读"的 2x2 补齐。

既有(第二意见 s18g):
  amp99  = 标签路线上"D 是诱饵"的落点格 +99  ⇒ 若读表,D 率应下降(与真相一致)
新增:
  amp99L = 标签路线上"D 正确(在最短路上)"的落点格 +99
           ⇒ 若读表,D 率也应下降 —— 但这与真相相反。用于判断"模型是否两侧都用表"
  const0 = 所有数字换成 0(保留 #)
           ⇒ 隔离"内容"与"存在一个长数字块"本身(控制格式/长度效应)

用法:
  python _e10_variants.py --src <e10probe/true> --out <e10probe>
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env

HDR = "各格到终点的真实距离(按行,不可达为#):"


def dist(env):
    from collections import deque
    s0 = env.init_state(); seen = {s0}; dq = deque([s0]); legal = {}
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


def parse_table(nl):
    head, body = nl.split(HDR, 1)
    rows = [r.strip() for r in body.strip().split(" / ")]
    tab = {}
    for i, row in enumerate(rows):
        for j, c in enumerate(row.split(",")):
            c = c.strip()
            if c.isdigit():
                tab[(i, j)] = int(c)
    return head + HDR, rows, tab


def render(head, rows):
    return head + " / ".join(rows)


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

src = [json.loads(l) for l in open(os.path.join(args.src, "samples.jsonl"), encoding="utf-8")]

variants = {"const0": [], "amp99L": []}
meta = {"const0": {"cells": 0}, "amp99L": {"cells": 0, "questions": 0}}
for r in src:
    # ---- const0 ----
    head, rows, tab = parse_table(r["views"]["nl"])
    new_rows = []
    for row in rows:
        cells = []
        for c in row.split(","):
            cells.append("#" if c.strip() == "#" else "0")
        new_rows.append(",".join(cells))
    r0 = json.loads(json.dumps(r))
    r0["views"]["nl"] = render(head, new_rows)
    variants["const0"].append(r0)
    meta["const0"]["cells"] += len(tab)

    # ---- amp99L: "D 正确"的落点格 +99 ----
    env = T1Env(r["params"]); D = dist(env)
    s = env.init_state()
    hit = 0
    for a in r["answer"]["actions"]:
        m0 = abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])
        legal = env.legal(s)
        md = {x: env.step(s, x) for x in legal if
              abs(env.step(s, x)[0] - env.goal[0]) + abs(env.step(s, x)[1] - env.goal[1]) < m0}
        if "D" in md and D.get(md["D"], 10**9) == D[s] - 1:
            cell = (md["D"][0], md["D"][1])
            if cell in tab:
                # 改写该格
                i, j = cell
                row = rows[i].split(",")
                row[j] = str(tab[cell] + 99)
                rows[i] = ",".join(x.strip() for x in row)
                tab[cell] += 99
                hit += 1
        s = env.step(s, a)
    r1 = json.loads(json.dumps(r))
    r1["views"]["nl"] = render(head, rows)
    variants["amp99L"].append(r1)
    if hit:
        meta["amp99L"]["questions"] += 1
        meta["amp99L"]["cells"] += hit

for name, recs in variants.items():
    d = os.path.join(args.out, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "samples.jsonl"), "w", encoding="utf-8") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"[var] {name}: {len(recs)} 行  {meta[name]}")
