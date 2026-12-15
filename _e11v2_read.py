# -*- coding: utf-8 -*-
"""E11-v2 判读:q_f(K) 曲线 + 配对 McNemar + 单调 + G2 + 自由运行。

用法: python _e11v2_read.py [--dir out_calib]
输入: e11_e11v2_{qf,free}_{in,mid,deep}_K{1..4}.json + e11_e11v2_summary.json
"""
import argparse
import collections
import json
import os
from math import comb

BANDS = ("in", "mid", "deep")


def load(d, kind, band, K):
    p = os.path.join(d, f"e11_e11v2_{kind}_{band}_K{K}.json")
    if not os.path.isfile(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="out_calib")
    args = ap.parse_args()
    d = args.dir

    qf, free = {}, {}
    for band in BANDS:
        for K in (1, 2, 3, 4):
            j = load(d, "qf", band, K)
            if j is not None:
                qf[(band, K)] = j
            jf = load(d, "free", band, K)
            if jf is not None:
                free[(band, K)] = jf

    print("== q_f(forced 单步正确率) ==")
    print(f"{'band':5s} " + " ".join(f"{'K'+str(k):>16s}" for k in (1, 2, 3, 4)))
    for band in BANDS:
        cells = []
        for K in (1, 2, 3, 4):
            j = qf.get((band, K))
            cells.append(f"{j['n_correct']:4d}/{j['n_forced']:<4d} {j['n_correct']/j['n_forced']:5.1%}" if j else "-")
        print(f"{band:5s} " + " ".join(f"{c:>16s}" for c in cells))

    print("\n== 自由运行(到终点且步数恰为最短) ==")
    for band in BANDS:
        cells = []
        for K in (1, 2, 3, 4):
            jf = free.get((band, K))
            cells.append(f"{sum(x[2] for x in jf['free'])}/{len(jf['free'])}" if jf else "-")
        print(f"{band:5s} " + "  ".join(f"K{k}:{c:>6s}" for k, c in zip((1, 2, 3, 4), cells)))

    print("\n== 主判据(冻结):深带 q_f(K=3) > q_f(K=1),配对 McNemar p<0.05,且 K=1..3 单调不减 ==")
    a1, a3 = qf.get(("deep", 1)), qf.get(("deep", 3))
    if not (a1 and a3):
        print("  缺 deep K=1/K=3 -> 主判据无法判定")
    else:
        d1 = {(r[0], r[2]): int(r[4]) for r in a1["rows"]}
        d3 = {(r[0], r[2]): int(r[4]) for r in a3["rows"]}
        keys = sorted(set(d1) & set(d3))
        b = sum(1 for k in keys if d1[k] == 1 and d3[k] == 0)
        c = sum(1 for k in keys if d1[k] == 0 and d3[k] == 1)
        p = mcnemar(b, c)
        print(f"  deep K=1 {a1['n_correct']}/{a1['n_forced']}={a1['n_correct']/a1['n_forced']:.4f} "
              f"-> K=3 {a3['n_correct']}/{a3['n_forced']}={a3['n_correct']/a3['n_forced']:.4f} "
              f"(Δ={100*(a3['n_correct']/a3['n_forced']-a1['n_correct']/a1['n_forced']):+.2f}pp)")
        print(f"  配对 {len(keys)}: 1->0 {b} / 0->1 {c}  McNemar p={p:.4g} -> "
              f"{'PASS' if (a3['n_correct']/a3['n_forced']>a1['n_correct']/a1['n_forced'] and p<0.05) else 'FAIL'}")
        # 按题符号
        per = collections.defaultdict(lambda: [0, 0, 0, 0])
        for (sid, jj) in keys:
            per[sid][0] += d1[(sid, jj)]; per[sid][1] += 1
            per[sid][2] += d3[(sid, jj)]; per[sid][3] += 1
        win = sum(1 for s, (g1, n1, g3, n3) in per.items() if g3 / n3 > g1 / n1)
        lose = sum(1 for s, (g1, n1, g3, n3) in per.items() if g3 / n3 < g1 / n1)
        tie = len(per) - win - lose
        print(f"  按题({len(per)} 题): 变好 {win} / 变差 {lose} / 持平 {tie}  p={mcnemar(win, lose):.3g}")

    for scope, ks in (("K∈{1,2,3}", (1, 2, 3)), ("K∈{1,2,3,4}", (1, 2, 3, 4))):
        if all(qf.get(("deep", K)) for K in ks):
            rr = [qf[("deep", K)]["n_correct"] / qf[("deep", K)]["n_forced"] for K in ks]
            mono = all(x <= y for x, y in zip(rr, rr[1:]))
            print(f"  单调 {scope}: {[round(x, 4) for x in rr]} -> {'是' if mono else '否'}")
        else:
            print(f"  单调 {scope}: 缺数据")

    print("\n== G2 门禁: abs_mean(g) >= 0.15 ==")
    sp = os.path.join(d, "e11_e11v2_summary.json")
    if os.path.isfile(sp):
        g = json.load(open(sp, encoding="utf-8")).get("gate")
        if g:
            print(f"  gate abs_mean={g['abs_mean']:.4f} mean={g['mean']:.4f} "
                  f"min={g['min']:.3f} max={g['max']:.3f} frac|g|>.1={g['frac_abs_gt_0.1']:.3f}")
            print(f"  G2 {'PASS' if g['abs_mean'] >= 0.15 else 'FAIL(循环体未充分激活)'}")
    else:
        print("  缺 summary json")

    print("\n== 自由运行深带 vs E17(同数据无循环 ctrl, 14/50) ==")
    for K in (1, 2, 3, 4):
        jf = free.get(("deep", K))
        if jf:
            k = sum(x[2] for x in jf["free"])
            print(f"  K={K}: {k}/{len(jf['free'])}  (vs E17 14 -> {k-14:+d})")


if __name__ == "__main__":
    main()
