# -*- coding: utf-8 -*-
"""实验 10a §10.1 的两个等长干预(修正 amp99 的位数污染)。

amp99 的问题是 +99 把两位数变三位数,表字符串长度跟着变 ⇒ 同时改了数值与分词。
本脚本只做"位数不变"的改写:

  ampT = 标签路线上"D 是诱饵"的落点格,换成**同为位数**、但偏离真值 ≥10 的数
         ⇒ 只动数值。若模型读数值,应放弃 D。
  ampF = 同一些落点格,换成 **cur-1**(假装"走 D 距离减 1",与正确步不可区分)
         ⇒ 若模型读数值,应被**诱**向 D(诱饵变成看起来最优的格)。
         仅当 cur-1 与真值位数相同时适用,其余状态剔除并计数。

两种变体都逐行断言:改写后的 nl 与 true 的 nl **字符数完全相等**。

用法:
  python _e10_variants2.py --src <e10probe/true> --out <e10probe>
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


def equal_len_wrong(v, cur_minus_1):
    """同位数、偏离 ≥10、且不巧等于 cur-1 的替代值。"""
    nd = len(str(v))
    for cand in (v - 20, v + 20, v - 10, v + 10, v + 30, v - 30):
        if cand <= 0 or len(str(cand)) != nd:
            continue
        if abs(cand - v) < 10:
            continue
        if cand == cur_minus_1:
            continue
        return cand
    return None


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

src = [json.loads(l) for l in open(os.path.join(args.src, "samples.jsonl"), encoding="utf-8")]

# 先扫一遍,确定每个(样本, 格)要被改成什么
plan = {"ampT": [], "ampF": []}      # [(sid, cell, newval)]
meta = {k: {"cells": 0, "questions": 0, "skip_digit": 0, "conflict": 0, "states": 0,
            "hard_states": 0, "hard_covered": 0} for k in ("ampT", "ampF")}

for r in src:
    sid = r["sample_id"]
    env = T1Env(r["params"]); D = dist(env)
    head, rows, tab = parse_table(r["views"]["nl"])
    wantT, wantF = {}, {}
    s = env.init_state()
    for a in r["answer"]["actions"]:
        m0 = abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])
        if "D" in env.legal(s):
            t = env.step(s, "D")
            if (abs(t[0] - env.goal[0]) + abs(t[1] - env.goal[1])) < m0 \
               and D.get(t, 10**9) != D[s] - 1 and (t[0], t[1]) in tab:
                cell = (t[0], t[1]); v = tab[cell]; cur1 = D[s] - 1
                meta["ampT"]["states"] += 1; meta["ampF"]["states"] += 1
                nt = equal_len_wrong(v, cur1)
                if nt is not None:
                    wantT.setdefault(cell, set()).add(nt)
                else:
                    meta["ampT"]["skip_digit"] += 1
                if len(str(cur1)) == len(str(v)) and cur1 > 0 and cur1 != v:
                    wantF.setdefault(cell, set()).add(cur1)
                else:
                    meta["ampF"]["skip_digit"] += 1
        s = env.step(s, a)
    for name, want, extra in (("ampT", wantT, 0), ("ampF", wantF, 0)):
        for cell, vals in want.items():
            if len(vals) != 1:
                meta[name]["conflict"] += 1
                continue
            plan[name].append((sid, cell, next(iter(vals))))

by_sid = {"ampT": {}, "ampF": {}}
for name in ("ampT", "ampF"):
    for sid, cell, v in plan[name]:
        by_sid[name].setdefault(sid, {})[cell] = v

for name in ("ampT", "ampF"):
    d = os.path.join(args.out, name)
    os.makedirs(d, exist_ok=True)
    qs = set(); nc = 0
    with open(os.path.join(d, "samples.jsonl"), "w", encoding="utf-8") as g:
        for r in src:
            sid = r["sample_id"]
            head, rows, tab = parse_table(r["views"]["nl"])
            mod = by_sid[name].get(sid, {})
            for (i, j), nv in mod.items():
                cells = rows[i].split(",")
                assert len(str(nv)) == len(str(tab[(i, j)])), (sid, i, j)
                cells[j] = str(nv)
                rows[i] = ",".join(c.strip() for c in cells)
                nc += 1
            new = head + " / ".join(rows)
            assert len(new) == len(r["views"]["nl"]), (sid, name, len(new), len(r["views"]["nl"]))
            r2 = json.loads(json.dumps(r))
            r2["views"]["nl"] = new
            g.write(json.dumps(r2, ensure_ascii=False) + "\n")
            if mod:
                qs.add(sid)
    meta[name]["cells"] = nc
    meta[name]["questions"] = len(qs)

for name in ("ampT", "ampF"):
    print(f"[var] {name}: cells={meta[name]['cells']} questions={meta[name]['questions']} "
          f"bait_states={meta[name]['states']} skip_digit={meta[name]['skip_digit']} "
          f"conflict={meta[name]['conflict']}")
