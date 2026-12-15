# -*- coding: utf-8 -*-
"""E18-ce-margin 判读:纯 one-hot CE + 成对 margin(去软目标)vs E17 / E18-margin,含旋转集等变。

用法: python _e18ce_read.py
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
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def fr(arm, band):
    d = load(arm, band)
    return None if d is None else {x[0]: int(x[2]) for x in d["free"]}


def paired(name, a, c):
    if a is None or c is None:
        print(f"  {name:36s} 缺数据")
        return
    p = sum(1 for k in c if c[k] and not a[k])
    q = sum(1 for k in c if a[k] and not c[k])
    print(f"  {name:36s} {sum(a.values()):2d} → {sum(c.values()):2d}  "
          f"仅右 {p:2d} / 仅左 {q:2d}  p={mcn(p, q):.3g}")


def first_err(arm, band):
    d = load(arm, band)
    if d is None:
        return None
    m = {}
    for r in d["rows"]:
        if r[6] == 0 and r[0] not in m:
            m[r[0]] = r[3]
    xs = sorted(m.values())
    return len(xs), (xs[len(xs) // 2] if xs else None)


def tmpl(arm, band):
    d = load(arm, band)
    if d is None:
        return None
    tm = {r[0]: r[2] for r in d["rows"]}
    c = collections.defaultdict(lambda: [0, 0])
    for x in d["free"]:
        c[tm.get(x[0], "?")][0] += int(x[2])
        c[tm.get(x[0], "?")][1] += 1
    return {k: f"{v[0]}/{v[1]}" for k, v in sorted(c.items())}


def arm_name(arm, suf):
    """E17 系列文件名把朝向放中间(e12_e17_rot180_*),其余放尾缀。"""
    if arm == "e17_orig":
        return "e17_" + (suf[1:] if suf else "orig")
    return arm + suf


ARMS = [("e17_orig", "E17 纯CE(基座)"), ("e18margin", "E18 soft+margin"),
        ("e18cemargin", "E18 CE+margin")]
ORI = [("", "原始"), ("_rot180", "旋转180°"), ("_rotfliph", "上下翻转")]

print("=" * 88)
print("E18-ce-margin 三带 × 三套朝向(自由运行,精确最优长度)")
print("=" * 88)
for suf, lab in ORI:
    for arm, a in ARMS:
        name = arm_name(arm, suf)
        cells = []
        for b in ("in", "mid", "deep"):
            f = fr(name, b)
            cells.append(f"{b}:{sum(f.values()):2d}/50" if f else f"{b}:  -")
        print(f"  {lab:8s} {a:18s} " + "  ".join(cells))

print("\n" + "=" * 88)
print("配对检验(同一批 50 题)")
print("=" * 88)
for b in ("in", "mid", "deep"):
    paired(f"E17 → CE+margin [{b}]", fr("e17_orig", b), fr("e18cemargin", b))
for b in ("in", "mid", "deep"):
    paired(f"soft+margin → CE+margin [{b}]", fr("e18margin", b), fr("e18cemargin", b))
print("  旋转集(同朝向 E17 vs CE+margin):")
for suf in ("_rot180", "_rotfliph"):
    for b in ("in", "mid", "deep"):
        paired(f"E17 → CE+margin {suf[1:]} [{b}]", fr(arm_name("e17_orig", suf), b), fr(arm_name("e18cemargin", suf), b))

print("\n" + "=" * 88)
print("带内守门(in ≥ E17−1 = 27)")
print("=" * 88)
e17_in = fr("e17_orig", "in")
a = fr("e18cemargin", "in")
if a and e17_in:
    d = sum(e17_in.values()) - sum(a.values())   # 降了几题
    print(f"  in {sum(e17_in.values())} → {sum(a.values())} (Δ{-d:+d} 题, 降 {d} 题) → "
          f"{'PASS' if d <= 1 else 'FAIL(可能早偏)'}")

print("\n" + "=" * 88)
print("first_err_step 中位(有错题的题)")
print("=" * 88)
for arm, lab in ARMS:
    cells = []
    for b in ("in", "mid", "deep"):
        r = first_err(arm, b)
        cells.append(f"{b}:{r[1]:>3}(错{r[0]:2d})" if r else f"{b}: -")
    print(f"  {lab:18s} " + "  ".join(cells))

print("\n" + "=" * 88)
print("深带按模板(corridor / rooms / gate)")
print("=" * 88)
for suf, lab in ORI:
    for arm, a in ARMS:
        t = tmpl(arm_name(arm, suf), "deep")
        if t:
            print(f"  {lab:8s} {a:18s} " + "  ".join(f"{k}:{v}" for k, v in t.items()))
        else:
            print(f"  {lab:8s} {a:18s} 缺")

print("\n  走满 120 步(深带):")
for suf, lab in ORI:
    for arm, a in ARMS:
        d = load(arm_name(arm, suf), "deep")
        if d:
            print(f"  {lab:8s} {a:18s} {sum(1 for x in d['free'] if x[1] >= 120):2d}/50")
