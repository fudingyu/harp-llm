# -*- coding: utf-8 -*-
"""实验 10a 预检门禁(P4):不跑模型,只校验 11 个变体的题面改动是否符合定义。

用法:
  python _e10a_verify.py --dir ../AutoClaw/harp-recheck/e10probe
"""
import argparse, json, os, collections, sys

HDR = "各格到终点的真实距离(按行,不可达为#):"
VARS = ["true", "notable", "shuffled", "plus7", "amp9", "amp99",
        "rowshift1", "colshift1", "rot180", "const0", "amp99L"]
EXPECT_AMP = {"amp9": 208, "amp99": 208, "amp99L": 2134}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def split_table(nl):
    if HDR not in nl:
        return None, None
    head, body = nl.split(HDR, 1)
    rows = [r.strip() for r in body.strip().split(" / ")]
    grid = []
    for row in rows:
        grid.append([("#" if c.strip() == "#" else int(c)) for c in row.split(",")])
    return head, grid


def render(head, grid):
    return head + HDR + " / ".join(",".join("#" if c == "#" else str(c) for c in r) for r in grid)


def manh(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def dp(env):
    from collections import deque
    s0 = env.init_state(); seen = {s0}; dq = deque([s0]); nxt = {}
    while dq:
        s = dq.popleft(); nxt[s] = [env.step(s, a) for a in env.legal(s)]
        for t in nxt[s]:
            if t not in seen:
                seen.add(t); dq.append(t)
    radj = collections.defaultdict(list)
    for s, ts in nxt.items():
        for t in ts:
            radj[t].append(s)
    D = {}; dq = deque()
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
ap.add_argument("--dir", required=True)
a = ap.parse_args()
D0 = a.dir
sys.path.insert(0, os.path.abspath("."))

ACTIONS = ("U", "D", "L", "R")
DMAP = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


class T1Env:
    """与 harpll.t1_value.T1Env 逐行等价的最小副本(避免分析脚本依赖 torch)。"""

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
        nhs = hs or (bool(self.gate) and (nr, nc) == self.sw)
        return (nr, nc, nhs)

    def is_goal(self, s):
        return (s[0], s[1]) == self.goal

R = {v: load(os.path.join(D0, v, "samples.jsonl")) for v in VARS if os.path.exists(os.path.join(D0, v, "samples.jsonl"))}
print(f"载入变体 {len(R)}/11: {sorted(R)}")

fail = []
# ---- 1. 行数与题号一致 ----
base_ids = [r["sample_id"] for r in R["true"]]
for v, recs in R.items():
    if len(recs) != 150:
        fail.append(f"{v}: {len(recs)} 行 ≠ 150")
    if [r["sample_id"] for r in recs] != base_ids:
        fail.append(f"{v}: 题号顺序与 true 不一致")
print(f"[1] 行数/题号: {'OK' if not fail else fail}")

# ---- 2. true 的表 vs 精确 DP(走廊/房间应全等;gate 应复现偏差) ----
mis = collections.Counter(); tot = collections.Counter()
for r in R["true"]:
    head, grid = split_table(r["views"]["nl"])
    env = T1Env(r["params"]); D = dp(env)
    tmpl = "gate" if "gate" in r["template_id"] else ("corridor" if "corridor" in r["template_id"] else "rooms")
    s = env.init_state()
    for act in r["answer"]["actions"]:
        s = env.step(s, act)
        i, j = s[0], s[1]
        if i < len(grid) and j < len(grid[i]) and grid[i][j] != "#":
            tot[tmpl] += 1
            if grid[i][j] != D.get(s):
                mis[tmpl] += 1
print("[2] true 表 vs 精确 DP(标签路线上落点):")
for t in ("corridor", "rooms", "gate"):
    print(f"      {t:9s} 不一致 {mis[t]}/{tot[t]} = {mis[t]/max(tot[t],1):.1%}")
if mis["corridor"] or mis["rooms"]:
    fail.append(f"true 表在走廊/房间上不一致 {mis['corridor']}/{mis['rooms']}")

# ---- 3. notable 无表 ----
bad = [r["sample_id"] for r in R.get("notable", []) if HDR in r["views"]["nl"]]
print(f"[3] notable 无表: {'OK' if not bad else f'{len(bad)} 题仍有表'}")

# ---- 4. const0 全 0 且 # 保留 ----
if "const0" in R:
    n0 = nsharp = 0; badc = 0
    for rt, rc in zip(R["true"], R["const0"]):
        _, g0 = split_table(rt["views"]["nl"]); _, g1 = split_table(rc["views"]["nl"])
        for r0, r1 in zip(g0, g1):
            for c0, c1 in zip(r0, r1):
                if c0 == "#":
                    nsharp += 1
                    badc += int(c1 != "#")
                else:
                    n0 += 1
                    badc += int(c1 != 0)
    print(f"[4] const0: 数字格 {n0} 全 0,`#` {nsharp} 保留,违规 {badc} {'OK' if badc == 0 else '✗'}")
    if badc:
        fail.append("const0 改动不符")

# ---- 5. plus7 全 +7 ----
if "plus7" in R:
    bad = 0
    for rt, rp in zip(R["true"], R["plus7"]):
        _, g0 = split_table(rt["views"]["nl"]); _, g1 = split_table(rp["views"]["nl"])
        for r0, r1 in zip(g0, g1):
            for c0, c1 in zip(r0, r1):
                bad += int(("#" if c0 == "#" else c0 + 7) != c1)
    print(f"[5] plus7 全 +7: 违规 {bad} {'OK' if bad == 0 else '✗'}")
    if bad:
        fail.append("plus7 改动不符")

# ---- 6. shuffled 数值多重集不变 ----
if "shuffled" in R:
    bad = 0
    for rt, rs in zip(R["true"], R["shuffled"]):
        _, g0 = split_table(rt["views"]["nl"]); _, g1 = split_table(rs["views"]["nl"])
        v0 = sorted(c for r in g0 for c in r if c != "#")
        v1 = sorted(c for r in g1 for c in r if c != "#")
        bad += int(v0 != v1)
    print(f"[6] shuffled 数值多重集不变: 违规 {bad} {'OK' if bad == 0 else '✗'}")
    if bad:
        fail.append("shuffled 改动不符")

# ---- 7. rot180 = 180° 旋转 ----
if "rot180" in R:
    bad = 0
    for rt, rr in zip(R["true"], R["rot180"]):
        _, g0 = split_table(rt["views"]["nl"]); _, g1 = split_table(rr["views"]["nl"])
        h, w = len(g0), len(g0[0])
        for i in range(h):
            for j in range(w):
                if g1[i][j] != g0[h - 1 - i][w - 1 - j]:
                    bad += 1
    print(f"[7] rot180 = 180° 旋转: 违规 {bad} {'OK' if bad == 0 else '✗'}")
    if bad:
        fail.append(f"rot180 改动不符({bad})")

# ---- 8. rowshift/colshift:行/列集合是置换 ----
for v in ("rowshift1", "colshift1"):
    if v not in R:
        continue
    bad = 0
    for rt, rv in zip(R["true"], R[v]):
        _, g0 = split_table(rt["views"]["nl"]); _, g1 = split_table(rv["views"]["nl"])
        if v == "rowshift1":
            k = lambda t: tuple(-1 if c == "#" else c for c in t)
            s0 = sorted((tuple(r) for r in g0), key=k)
            s1 = sorted((tuple(r) for r in g1), key=k)
        else:
            k = lambda t: tuple(-1 if c == "#" else c for c in t)
            s0 = sorted((tuple(r[j] for r in g0) for j in range(len(g0[0]))), key=k)
            s1 = sorted((tuple(r[j] for r in g1) for j in range(len(g1[0]))), key=k)
        bad += int(s0 != s1)
    print(f"[8] {v} 是行/列置换: 违规 {bad} {'OK' if bad == 0 else '✗'}")
    if bad:
        fail.append(f"{v} 不是纯置换({bad})")

# ---- 9. amp9/amp99/amp99L 改动格数 + 位置正确性 ----
for v, sign in (("amp9", 9), ("amp99", 99), ("amp99L", 99)):
    if v not in R:
        continue
    cells = 0; qs = 0; wrong_pos = 0; wrong_delta = 0
    for rt, rv in zip(R["true"], R[v]):
        head, g0 = split_table(rt["views"]["nl"]); _, g1 = split_table(rv["views"]["nl"])
        env = T1Env(rt["params"]); D = dp(env)
        s = env.init_state()
        want = {}
        for act in rt["answer"]["actions"]:
            if "D" in env.legal(s):
                s1 = env.step(s, "D")
                dec = (manh(env, s1) < manh(env, s) and D.get(s1, 10 ** 9) != D.get(s, -1) - 1)
                ok = (manh(env, s1) < manh(env, s) and D.get(s1, 10 ** 9) == D.get(s, -1) - 1)
                if (v in ("amp9", "amp99") and dec) or (v == "amp99L" and ok):
                    want[(s1[0], s1[1])] = 1
            s = env.step(s, act)
        changed = set()
        for i in range(len(g0)):
            for j in range(len(g0[i])):
                if g0[i][j] != g1[i][j]:
                    changed.add((i, j))
                    if g0[i][j] == "#" or g1[i][j] != g0[i][j] + sign:
                        wrong_delta += 1
        wrong_pos += len(changed - set(want))
        cells += len(changed)
        qs += int(bool(changed))
    print(f"[9] {v}: 改动 {cells} 格 / {qs} 题  期望格数 {EXPECT_AMP[v]} "
          f"| 位置不符 {wrong_pos} | 增量不符 {wrong_delta} "
          f"{'OK' if (cells == EXPECT_AMP[v] and wrong_pos == 0 and wrong_delta == 0) else '✗'}")
    if cells != EXPECT_AMP[v] or wrong_pos or wrong_delta:
        fail.append(f"{v} 改动不符(cells={cells},pos={wrong_pos},delta={wrong_delta})")

print()
if fail:
    print("P4 门禁: **未通过**")
    for f in fail:
        print("  ✗", f)
    sys.exit(1)
print("P4 门禁: **通过**(11 变体全部符合定义)")
