# -*- coding: utf-8 -*-
"""E20 判读:联合训练模型的两套读出头(LM 头 / 四邻 Δ̂ argmin 头)× 三套朝向。

用法: python _e20_read.py
读 out_calib/e12_e20_{lm,reg}_{orig,rot180,rotfliph}_{in,mid,deep}.json
对照:E17 / E18-ce-margin 的 e12_* 文件;判据见 PREREG-E20。
"""
import collections
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_calib")

ORI = ("orig", "rot180", "rotfliph")
BANDS = ("in", "mid", "deep")


def mcn(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(name):
    p = os.path.join(OUT, f"e12_{name}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def fr(name, band):
    d = load(f"{name}_{band}")
    return None if d is None else {x[0]: int(x[2]) for x in d["free"]}


def tmpl(name, band):
    d = load(f"{name}_{band}")
    if d is None:
        return None
    tm = {r[0]: r[2] for r in d["rows"]}
    c = collections.defaultdict(lambda: [0, 0])
    for x in d["free"]:
        c[tm.get(x[0], "?")][0] += int(x[2])
        c[tm.get(x[0], "?")][1] += 1
    return {k: f"{v[0]}/{v[1]}" for k, v in sorted(c.items())}


def paired(name, a, b):
    if a is None or b is None:
        print(f"  {name:32s} 缺数据")
        return None
    p = sum(1 for k in b if b[k] and not a[k])
    q = sum(1 for k in a if a[k] and not b[k])
    print(f"  {name:32s} {sum(a.values()):2d} → {sum(b.values()):2d}  "
          f"仅右 {p:2d} / 仅左 {q:2d}  p={mcn(p, q):.3g}")
    return p, q


HEADS = [("e20_lm", "E20-LM"), ("e20_reg", "E20-regΔ")]

print("=" * 92)
print("E20 三带 × 三套朝向(自由运行,精确最优长度)")
print("=" * 92)
for head, lab in HEADS:
    for o in ORI:
        cells = []
        for b in BANDS:
            f = fr(f"{head}_{o}", b)
            cells.append(f"{b}:{sum(f.values()):2d}/50" if f else f"{b}:  -")
        print(f"  {lab:9s} {o:9s} " + "  ".join(cells))
print("  对照:E17(orig/rot180/rotfliph)= 28/22/14 | 20/13/17 | 26/23/18")
print("        E18-ce-margin           = 34/24/17 | 35/22/17 | 30/27/19")

print("\n" + "=" * 92)
print("配对 vs E17(同朝向,原始)")
print("=" * 92)
for head, lab in HEADS:
    for b in BANDS:
        paired(f"{lab} vs E17 [{b}]", fr("e17_orig", b), fr(f"{head}_orig", b))

print("\n" + "=" * 92)
print("深带按模板(corridor / rooms / gate) + 走满 120 步")
print("=" * 92)
for head, lab in HEADS:
    for o in ORI:
        t = tmpl(f"{head}_{o}", "deep")
        d = load(f"{head}_{o}_deep")
        if t:
            print(f"  {lab:9s} {o:9s} " + "  ".join(f"{k}:{v}" for k, v in t.items()) +
                  f"  120步:{sum(1 for x in d['free'] if x[1] >= 120):2d}/50")
        else:
            print(f"  {lab:9s} {o:9s} 缺")

print("\n" + "=" * 92)
print("预注册判据:任一读出头 orig 深带≥22 + 非门类≥6/34 + 带内≥27 + 旋转深带≥orig−5")
print("=" * 92)
for head, lab in HEADS:
    f_deep = fr(f"{head}_orig", "deep")
    f_in = fr(f"{head}_orig", "in")
    if f_deep is None or f_in is None:
        print(f"  {lab}: 缺数据")
        continue
    t = tmpl(f"{head}_orig", "deep")
    ng = 0
    for k in ("corridor", "rooms"):
        if k in t:
            ng += int(t[k].split("/")[0])
    rot_ok = all((fr(f"{head}_{o}", "deep") is not None) and
                 sum(fr(f"{head}_{o}", "deep").values()) >= sum(f_deep.values()) - 5
                 for o in ("rot180", "rotfliph"))
    ok = (sum(f_deep.values()) >= 22 and ng >= 6 and
          sum(f_in.values()) >= 27 and rot_ok)
    print(f"  {lab:9s} deep={sum(f_deep.values()):2d} 非门类={ng}/34 "
          f"in={sum(f_in.values()):2d} 旋转不降>5={rot_ok} -> "
          f"{'PASS(突破)' if ok else '未达'}")
