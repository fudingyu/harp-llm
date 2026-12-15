# -*- coding: utf-8 -*-
"""实验 11 判读:只读落盘 JSON,逐格复算 + 按预注册判据出判决。

用法:
  python _e11_read.py --dir out_e11_dl
输入(评测脚本产出):
  e11_<tag>_qf_<band>_K<K>.json   {"n_forced","n_correct","rows":[[sid,tpl,j,nkeep,ok,gold,chosen],...]}
  e11_<tag>_free_<band>_K<K>.json {"free":[[sid,steps,ok],...]}
  e11_<tag>_summary.json          {"<band>":{"qf":{K:[nc,nf]},"free":{K:[k,n]}}, "gate":{...}}
"""
import argparse
import glob
import json
import os
import collections
from math import comb

BANDS = ("in", "mid", "deep")


def fisher_1s(a, n1, b, n2):
    """H0: p1<=p2, H1: p1>p2(group1 = 分子 a/n1)。"""
    N, K, n = n1 + n2, a + b, n1
    if N == 0 or K == 0 or n == 0:
        return 1.0
    tot = comb(N, K)
    p = 0.0
    for x in range(a, min(K, n) + 1):
        if 0 <= n - x <= N - K:
            p += comb(K, x) * comb(N - K, n - x) / tot
    return p


def mcnemar(b, c):
    """配对 McNemar 精确双尾。b/c = 1→0 / 0→1 的翻转数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(d, tag, kind, band, K):
    p = os.path.join(d, f"e11_{tag}_{kind}_{band}_K{K}.json")
    if not os.path.isfile(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="out_e11_dl")
    args = ap.parse_args()
    d = args.dir

    tags = sorted({os.path.basename(p).split("_")[1]
                   for p in glob.glob(os.path.join(d, "e11_*_qf_*.json"))})
    print(f"[read] 目录 {d} 臂={tags}")

    qf = {}
    free = {}
    for tag in tags:
        for band in BANDS:
            for K in (1, 2, 3, 4):
                j = load(d, tag, "qf", band, K)
                if j is not None:
                    qf[(tag, band, K)] = (j["n_correct"], j["n_forced"], j["rows"])
                    # 自复算(不信 n_correct)
                    rr = j["rows"]
                    nc = sum(r[4] for r in rr)
                    if nc != j["n_correct"] or len(rr) != j["n_forced"]:
                        print(f"[WARN] {tag}/{band}/K{K} 自复算不一致 "
                              f"{nc}/{len(rr)} vs {j['n_correct']}/{j['n_forced']}")
                jf = load(d, tag, "free", band, K)
                if jf is not None:
                    k = sum(x[2] for x in jf["free"])
                    free[(tag, band, K)] = (k, len(jf["free"]))

    print("\n== q_f(forced 单步正确率)==")
    print(f"{'arm':4s} {'band':5s} " + " ".join(f"{'K'+str(k):>14s}"
                                                for k in (1, 2, 3, 4)))
    for tag in tags:
        for band in BANDS:
            cells = []
            for K in (1, 2, 3, 4):
                v = qf.get((tag, band, K))
                cells.append(f"{v[0]:4d}/{v[1]:<4d} {v[0]/v[1]:5.1%}"
                             if v else f"{'-':>14s}")
            print(f"{tag:4s} {band:5s} " + " ".join(f"{c:>14s}" for c in cells))

    print("\n== 自由运行(到终点且步数恰为最短)==")
    for tag in tags:
        for band in BANDS:
            cells = []
            for K in (1, 2, 3, 4):
                v = free.get((tag, band, K))
                cells.append(f"{v[0]:2d}/{v[1]:<2d}" if v else "-")
            print(f"{tag:4s} {band:5s} " + "  ".join(f"K{k}:{c:>6s}"
                                                     for k, c in
                                                     zip((1, 2, 3, 4), cells)))

    print("\n== 判据(预注册 §5.2/§5.4 + §8.1 事前修正)==")
    a1 = qf.get(("A", "deep", 1))
    a3 = qf.get(("A", "deep", 3))
    if not (a1 and a3):
        print("  缺 A 的深带 K=1 或 K=3 ⇒ 主判据无法判定(按 P2 记该读数失败)")
    else:
        d1 = {(r[0], r[2]): int(r[4]) for r in a1[2]}
        d3 = {(r[0], r[2]): int(r[4]) for r in a3[2]}
        keys = sorted(set(d1) & set(d3))
        b = sum(1 for k in keys if d1[k] == 1 and d3[k] == 0)
        c = sum(1 for k in keys if d1[k] == 0 and d3[k] == 1)
        pm = mcnemar(b, c)
        print(f"P1 深带 q_f(K=1) {a1[0]}/{a1[1]}={a1[0]/a1[1]:.4f} → "
              f"K=3 {a3[0]}/{a3[1]}={a3[0]/a3[1]:.4f}; "
              f"Δ={100*(a3[0]/a3[1]-a1[0]/a1[1]):+.2f}pp")
        print(f"  配对状态 {len(keys)}:1→0 {b} / 0→1 {c} ⇒ McNemar 双尾 p={pm:.3g}")
        per = collections.defaultdict(lambda: [0, 0, 0, 0])
        for (sid, jj) in keys:
            per[sid][0] += d1[(sid, jj)]; per[sid][1] += 1
            per[sid][2] += d3[(sid, jj)]; per[sid][3] += 1
        win = sum(1 for s, (g1, n1, g3, n3) in per.items() if g3 / n3 > g1 / n1)
        lose = sum(1 for s, (g1, n1, g3, n3) in per.items() if g3 / n3 < g1 / n1)
        tie = len(per) - win - lose
        ps = mcnemar(win, lose)
        print(f"  按题({len(per)} 题):变好 {win} / 变差 {lose} / 持平 {tie} ⇒ 符号检验 p={ps:.3g}")
        print("  ⇒ 判定:状态级 p<0.05 且题级同向 ⇒ PASS;状态级显著但题级不显著"
              " ⇒ 只写「q_f 上升集中在少数题(模板效应),未转化为题级成功率」")
        for scope, ks in (("K∈{1,2,3}", (1, 2, 3)), ("K∈{1,2,3,4}", (1, 2, 3, 4))):
            miss = [K for K in ks if ("A", "deep", K) not in qf]
            if miss:
                print(f"P2 单调 {scope}:缺 K={miss} ⇒ 按 P2 该读数失败(不静默少点)")
                continue
            rr = [qf[("A", "deep", K)][0] / qf[("A", "deep", K)][1] for K in ks]
            mono = all(x <= y for x, y in zip(rr, rr[1:]))
            print(f"P2 单调 {scope}:{[round(x, 4) for x in rr]} → {'是' if mono else '否'}")
        print("  ⇒ 主判据的单调只取 K∈{1,2,3};K=4 是外推,单列不判。")

    print("G1 配方一致(冻结口径:深带 q_f ≤1.5pp;自由运行深带 ≤4 题)")
    for band in ("in", "mid", "deep"):
        x = qf.get(("A", band, 1)); y = qf.get(("C", band, 1))
        if x and y:
            dd = 100 * (x[0] / x[1] - y[0] / y[1])
            tag = ""
            if band == "deep":
                tag = "  ← 判据" + (" PASS" if abs(dd) <= 1.5 else " FAIL")
            print(f"  {band:5s} A(K=1) {x[0]}/{x[1]} vs C {y[0]}/{y[1]} Δ={dd:+.2f}pp{tag}")
    fa = free.get(("A", "deep", 1)); fc = free.get(("C", "deep", 1))
    if fa and fc:
        dd = fa[0] - fc[0]
        print(f"  G1b 自由运行深带 A {fa[0]}/{fa[1]} vs C {fc[0]}/{fc[1]} Δ={dd:+d} 题"
              f"(≤4 题){' PASS' if abs(dd) <= 4 else ' FAIL'}")
    else:
        print("  G1b 缺 A 或 C 的自由运行深带落盘")

    a3 = qf.get(("A", "deep", 3)); b1 = qf.get(("B", "deep", 1)); c1 = qf.get(("C", "deep", 1))
    if a3 and b1 and c1:
        print(f"算力对照:A(K=3) {a3[0]}/{a3[1]}={a3[0]/a3[1]:.4f} | B {b1[0]}/{b1[1]}={b1[0]/b1[1]:.4f}"
              f" | C {c1[0]}/{c1[1]}={c1[0]/c1[1]:.4f}  "
              f"Δ(A-B)={100*(a3[0]/a3[1]-b1[0]/b1[1]):+.2f}pp  "
              f"Δ(B-C)={100*(b1[0]/b1[1]-c1[0]/c1[1]):+.2f}pp")
        print("  注:跨臂不同权重 ⇒ 只报 Δpp,不能配对;方向按 §5.5 冻结措辞。")

    sp = os.path.join(d, "e11_A_summary.json")
    if os.path.isfile(sp):
        g = json.load(open(sp, encoding="utf-8")).get("gate")
        if g:
            ok = g["abs_mean"] > 0.02
            print(f"G2 门 abs_mean={g['abs_mean']:.4f} → "
                  f"{'PASS' if ok else 'FAIL(只能写门未开,不得写循环无效)'}")
        else:
            print("G2 缺 gate 字段")
    else:
        print("G2 缺 e11_A_summary.json")


if __name__ == "__main__":
    main()
