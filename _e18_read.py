# -*- coding: utf-8 -*-
"""E18 判读:软目标(soft) / 软目标+Margin(margin) vs E17(纯单热 CE 基座)。

读数:三带解题率、配对 McNemar、带内守门(≥ E17−2pp)、first_err_step 中位数、
深带模板拆解。用法: python _e18_read.py
"""
import collections
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_calib")


def mcn(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(arm, band):
    p = os.path.join(OUT, f"e12_{arm}_{band}.json")
    if not os.path.isfile(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def fr(arm, band):
    d = load(arm, band)
    if d is None:
        return None
    return {x[0]: int(x[2]) for x in d["free"]}


def paired(name, a, c):
    if a is None or c is None:
        print(f"  {name:32s} 缺数据")
        return
    p = sum(1 for k in c if c[k] and not a[k])
    q = sum(1 for k in c if a[k] and not c[k])
    print(f"  {name:32s} {sum(a.values()):2d} → {sum(c.values()):2d}  "
          f"仅右 {p:2d} / 仅左 {q:2d}  p={mcn(p, q):.3g}")


def first_err_map(arm, band):
    """sid → 第一个非最优动作的步号(0-based)。"""
    d = load(arm, band)
    if d is None:
        return None
    out = {}
    for r in d["rows"]:
        sid, j, good = r[0], r[3], r[6]
        if good == 0 and sid not in out:
            out[sid] = j
    return out


def med(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[len(xs) // 2]


ARMS = ["e17_orig", "e18soft", "e18margin"]
LAB = {"e17_orig": "E17 纯CE(基座)", "e18soft": "E18 软目标",
       "e18margin": "E18 软+Margin"}

print("=" * 88)
print("E18 三带解题率(自由运行,精确最优长度)")
print("=" * 88)
for arm in ARMS:
    cells = []
    for b in ("in", "mid", "deep"):
        f = fr(arm, b)
        cells.append(f"{b}:{sum(f.values()):2d}/50" if f else f"{b}:  -")
    print(f"  {LAB[arm]:18s} " + "  ".join(cells))

print("\n" + "=" * 88)
print("配对检验(同一批 50 题,vs E17 纯CE 基座)")
print("=" * 88)
for arm in ("e18soft", "e18margin"):
    for b in ("in", "mid", "deep"):
        paired(f"{arm} vs E17 [{b}]", fr("e17_orig", b), fr(arm, b))

print("\n" + "=" * 88)
print("带内守门(带内不得比 E17 低 >2pp = 50 题里 >1 题)")
print("=" * 88)
e17_in = fr("e17_orig", "in")
for arm in ("e18soft", "e18margin"):
    a = fr(arm, "in")
    if a is None or e17_in is None:
        print(f"  {arm}: 缺数据"); continue
    d = sum(e17_in.values()) - sum(a.values())
    print(f"  {arm:10s} in {sum(e17_in.values())} → {sum(a.values())} "
          f"(降 {d} 题 = {d * 2:.1f}pp) -> "
          f"{'PASS' if d <= 1 else 'FAIL(可能早偏)'}")

print("\n" + "=" * 88)
print("first_err_step(第一个非最优动作;有错题的题上取中位)")
print("=" * 88)
for arm in ARMS:
    cells = []
    for b in ("in", "mid", "deep"):
        m = first_err_map(arm, b)
        if m is None:
            cells.append(f"{b}: -"); continue
        cells.append(f"{b}: 错{len(m):2d}题 中位{str(med(list(m.values()))):>3s}")
    print(f"  {LAB[arm]:18s} " + "  ".join(cells))

print("\n" + "=" * 88)
print("深带按模板(corridor / rooms / gate)")
print("=" * 88)
for arm in ARMS:
    d = load(arm, "deep")
    if d is None:
        print(f"  {arm:12s} 缺"); continue
    f = {x[0]: int(x[2]) for x in d["free"]}
    tm = {r[0]: r[2] for r in d["rows"]}
    c = collections.defaultdict(lambda: [0, 0])
    for sid, ok in f.items():
        c[tm.get(sid, "?")][0] += ok
        c[tm.get(sid, "?")][1] += 1
    ng = (c["corridor"][0] + c["rooms"][0], c["corridor"][1] + c["rooms"][1])
    line = "  ".join(f"{k}:{v[0]}/{v[1]}" for k, v in sorted(c.items()))
    print(f"  {LAB[arm]:18s} {line}  非门类:{ng[0]}/{ng[1]}")
