# -*- coding: utf-8 -*-
"""补一个变体 amp99S:把深带走廊+房间、"标签路线上 D 是诱饵"的**全部**落点格 +99。

与既有 amp99 的区别:amp99 跳过了"该格同时是某步最优落点"的格(57 个),
导致硬子集(深度≥5)里只有 68/96 个状态被真正干预。amp99S 全改(265 格),
把这 57 个也覆盖,用于把主判读的 n 从 68 提到 96。

代价:这 57 个格在其他状态上会与"最优落点"冲突(表自相矛盾)。
因此 amp99S **只用于提高 n 的辅助判读**,主判读仍以 amp99(无冲突版)为准;
两者结论一致才写进结论。

用法:
  python _e10a_amp_all.py --src <e10probe/true> --out <e10probe>
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HDR = "各格到终点的真实距离(按行,不可达为#):"
ACTIONS = ("U", "D", "L", "R")
DMAP = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


class T1Env:
    def __init__(self, params):
        self.w, self.h = params["w"], params["h"]
        self.start = tuple(params["start"])
        self.goal = tuple(params["goal"])
        self.obs = {tuple(o) for o in params["obstacles"]}
        self.gate = params["gate"]
        self.gc = tuple(self.gate["gate_cell"]) if self.gate else None
        self.sw = tuple(self.gate["switch"]) if self.gate else None

    def init_state(self):
        r, c = self.start
        return (r, c, bool(self.gate) and (r, c) == self.sw)

    def legal(self, s):
        r, c, hs = s
        out = []
        for act in ACTIONS:
            dr, dc = DMAP[act]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < self.h and 0 <= nc < self.w):
                continue
            if (nr, nc) in self.obs:
                continue
            if self.gate and (nr, nc) == self.gc and not hs:
                continue
            out.append(act)
        return out

    def step(self, s, act):
        r, c, hs = s
        dr, dc = DMAP[act]
        nr, nc = r + dr, c + dc
        return (nr, nc, hs or (bool(self.gate) and (nr, nc) == self.sw))

    def is_goal(self, s):
        return (s[0], s[1]) == self.goal


def manh(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def dp(env):
    from collections import deque
    s0 = env.init_state(); seen = {s0}; dq = deque([s0]); nxt = {}
    while dq:
        x = dq.popleft(); nxt[x] = [env.step(x, a) for a in env.legal(x)]
        for t in nxt[x]:
            if t not in seen:
                seen.add(t); dq.append(t)
    radj = {}
    for x, ts in nxt.items():
        for t in ts:
            radj.setdefault(t, []).append(x)
    D = {}; dq = deque()
    for x in seen:
        if env.is_goal(x):
            D[x] = 0; dq.append(x)
    while dq:
        t = dq.popleft()
        for x in radj.get(t, []):
            if x not in D:
                D[x] = D[t] + 1; dq.append(x)
    return D


def split_table(nl):
    head, body = nl.split(HDR, 1)
    grid = [["#" if c.strip() == "#" else int(c) for c in row.split(",")]
            for row in body.strip().split(" / ")]
    return head + HDR, grid


def render(head, grid):
    return head + " / ".join(",".join("#" if c == "#" else str(c) for c in r) for r in grid)


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--amount", type=int, default=99)
ap.add_argument("--splits", default="ood_len3",
                help="只改这些 split_role(与既有 amp99 同范围:深带)")
ap.add_argument("--tmpl", default="corridor,rooms",
                help="只改这些模板(gate 题的表本身不可信,排除)")
args = ap.parse_args()

recs = [json.loads(l) for l in open(os.path.join(args.src, "samples.jsonl"), encoding="utf-8")]
want = set(x.strip() for x in args.splits.split(",") if x.strip())
wantt = set(x.strip() for x in args.tmpl.split(",") if x.strip())
out = []
cells = 0; qs = 0
for r in recs:
    env = T1Env(r["params"]); D = dp(env)
    head, grid = split_table(r["views"]["nl"])
    s = env.init_state()
    hit = set()
    if r.get("split_role") in want and any(t in r.get("template_id", "") for t in wantt):
        for a in r["answer"]["actions"]:
            if "D" in env.legal(s):
                s1 = env.step(s, "D")
                if manh(env, s1) < manh(env, s) and D.get(s1, 10 ** 9) != D.get(s, -1) - 1:
                    i, j = s1[0], s1[1]
                    if grid[i][j] != "#":
                        hit.add((i, j))
            s = env.step(s, a)
    if hit:
        for i, j in hit:
            grid[i][j] += args.amount
        cells += len(hit); qs += 1
    r2 = json.loads(json.dumps(r))
    r2["views"]["nl"] = render(head, grid)
    out.append(r2)

d = os.path.join(args.out, "amp99S")
os.makedirs(d, exist_ok=True)
with open(os.path.join(d, "samples.jsonl"), "w", encoding="utf-8") as f:
    for x in out:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
print(f"[var] amp99S: {len(out)} 行  改动 {cells} 格 / {qs} 题")
