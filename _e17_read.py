# -*- coding: utf-8 -*-
"""E17 判读:双锚(单变量锚 E16、绝对锚 M50r)+ 模板拆解 + 配对检验。

用法: python _e17_read.py
读 out_calib/e12_e17_{orig,rot180,rotfliph}_{in,mid,deep}.json 与既有基线。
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


def tmpl(arm, band):
    d = load(arm, band)
    if d is None:
        return {}
    return {r[0]: r[2] for r in d["rows"]}


def paired(name, a, c, band):
    if a is None or c is None:
        print(f"  {name:28s} 缺数据"); return
    p = sum(1 for k in c if c[k] and not a[k])
    q = sum(1 for k in c if a[k] and not c[k])
    print(f"  {name:28s} {sum(a.values()):2d} → {sum(c.values()):2d}  "
          f"仅右 {p:2d} / 仅左 {q:2d}  p={mcn(p, q):.3g}")


print("=" * 88)
print("E17 三套朝向(2D 网格)")
print("=" * 88)
for arm, lab in (("e17_orig", "原始(右下)  "), ("e17_rot180", "旋转180°(左上)"),
                 ("e17_rotfliph", "上下翻转(右上)")):
    cells = []
    for b in ("in", "mid", "deep"):
        f = fr(arm, b)
        cells.append(f"{b}:{sum(f.values()):2d}/50" if f else f"{b}:  -")
    print(f"  {lab} " + "  ".join(cells))

print("\n" + "=" * 88)
print("双锚 1:单变量锚 E17 vs E16(同 mix_M50_d4,只换 1D→2D)")
print("=" * 88)
for b in ("in", "mid", "deep"):
    paired(f"E16 → E17  [{b}]", fr("e16_orig", b), fr("e17_orig", b), b)
print("  同朝向的旋转集:")
for arm_a, arm_c, lab in (("e16_rot180", "e17_rot180", "rot180"),
                          ("e16_rotfliph", "e17_rotfliph", "rotfliph")):
    for b in ("in", "mid", "deep"):
        paired(f"E16→E17 {lab} [{b}]", fr(arm_a, b), fr(arm_c, b), b)

print("\n" + "=" * 88)
print("双锚 2:绝对锚 E17 vs M50r(1D 无增广)")
print("=" * 88)
for b in ("in", "mid", "deep"):
    paired(f"M50r → E17  [{b}]", fr("m50r", b), fr("e17_orig", b), b)

print("\n" + "=" * 88)
print("深带按模板(corridor / rooms / gate)")
print("=" * 88)
for arm in ("m50r", "e16_orig", "e17_orig", "e17_rot180", "e17_rotfliph"):
    t = tmpl(arm, "deep"); f = fr(arm, "deep")
    if f is None:
        print(f"  {arm:14s} 缺"); continue
    c = collections.defaultdict(lambda: [0, 0])
    for sid, ok in f.items():
        c[t.get(sid, "?")][0] += ok; c[t.get(sid, "?")][1] += 1
    ng = (c["corridor"][0] + c["rooms"][0], c["corridor"][1] + c["rooms"][1])
    line = "  ".join(f"{k}:{v[0]}/{v[1]}" for k, v in sorted(c.items()))
    print(f"  {arm:14s} {line}  非门类:{ng[0]}/{ng[1]}")

print("\n" + "=" * 88)
print("走满 120 步的题数(深带,看看是否还在振荡)")
print("=" * 88)
for arm in ("m50r", "e16_orig", "e17_orig", "e17_rot180", "e17_rotfliph"):
    d = load(arm, "deep")
    if d is None:
        continue
    st = [x[1] for x in d["free"]]
    print(f"  {arm:14s} 中位步数 {sorted(st)[len(st) // 2]:3d}  走满120 {sum(1 for s in st if s >= 120):2d}/50")
