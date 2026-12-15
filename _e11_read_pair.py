# -*- coding: utf-8 -*-
"""实验 11 独立判读(复核侧)—— 配对检验 + 题级聚类,不信任任何汇总表。

与执行方 `_e11_read.py` 的区别(也是 2026-12-13 审核提出的四处):
  1. 主检验用**配对 McNemar**(同权重、同状态,K=1 vs K=3),不是把两个 n=1288 当独立样本做 Fisher;
  2. 并列给出**按题聚合**(50 题一题一票)的配对结果 —— 状态级会因同题多状态而虚高;
  3. G1 按冻结口径查**深带** q_f(≤1.5pp)与**自由运行深带**(≤4 题);
  4. 单调判据同时报 K∈{1,2,3}(对照+训练范围)与 K∈{1,2,3,4}(含外推点);
     缺任一 K 时明确标注,不静默少点。

用法:
  python _e11_read_pair.py --dir out_e11_dl
输入(与 `_e11_loop_eval.py` 一致):
  e11_<tag>_qf_<band>_K<K>.json    {"n_forced","n_correct","rows":[[sid,tpl,j,nkeep,ok,gold,chosen],...]}
  e11_<tag>_free_<band>_K<K>.json  {"free":[[sid,steps,ok],...]}
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

BANDS = ("in", "mid", "deep")
# 预注册 §5.1 的预数(50 题口径)。对不上说明总体漂了,先报出来。
EXPECT_N = {"in": 651, "mid": 957, "deep": 1288}


def mcnemar_exact(b, c):
    """双尾精确二项。b/c = 两个方向的不一致计数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def sign_test(win, lose):
    return mcnemar_exact(win, lose)


def load_json(d, name):
    p = os.path.join(d, name)
    if not os.path.isfile(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def pair_rows(ra, rb):
    """把两份 rows 按 (sid,j) 对齐;返回 [(key, ok_a, ok_b)],以及两侧缺失数。"""
    da = {(r[0], r[2]): int(r[4]) for r in ra}
    db = {(r[0], r[2]): int(r[4]) for r in rb}
    keys = sorted(set(da) & set(db))
    miss = (len(set(da) - set(db)), len(set(db) - set(da)))
    return [(k, da[k], db[k]) for k in keys], miss


def paired_report(name, pairs, ok_a, ok_b):
    """ok_a/ok_b: 报 '变好' 的判据下,哪个是后者。返回 (b, c, p)。"""
    b = sum(1 for _, x, y in pairs if x == 1 and y == 0)   # 1→0
    c = sum(1 for _, x, y in pairs if x == 0 and y == 1)   # 0→1
    print(f"  {name}: 翻转 1→0 = {b}, 0→1 = {c}, 净 {c - b:+d};"
          f"McNemar 双尾 p = {mcnemar_exact(b, c):.3g}")
    return b, c


def per_problem(pairs):
    """每题聚合正确率,返回 {sid: [ok_sum, n]} 两份。"""
    g = defaultdict(lambda: [0, 0, 0, 0])
    for (sid, _j), x, y in pairs:
        g[sid][0] += x
        g[sid][1] += 1
        g[sid][2] += y
        g[sid][3] += 1
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="out_e11_dl")
    ap.add_argument("--primary-k", type=int, default=3, help="主判据的 K(对照是 K=1)")
    args = ap.parse_args()
    d = args.dir

    tags = sorted({os.path.basename(p).split("_")[1]
                   for p in glob.glob(os.path.join(d, "e11_*_qf_*.json"))})
    if not tags:
        raise SystemExit(f"[read] {d} 下没有 e11_*_qf_*.json")
    print(f"[read] 目录 {d}  臂={tags}")

    qf, free = {}, {}
    for tag in tags:
        for band in BANDS:
            for K in (1, 2, 3, 4):
                j = load_json(d, f"e11_{tag}_qf_{band}_K{K}.json")
                if j is not None:
                    nc = sum(r[4] for r in j["rows"])
                    qf[(tag, band, K)] = (nc, len(j["rows"]))
                    if nc != j["n_correct"] or len(j["rows"]) != j["n_forced"]:
                        print(f"[WARN] {tag}/{band}/K{K} 自复算不一致 "
                              f"{nc}/{len(j['rows'])} vs {j['n_correct']}/{j['n_forced']}")
                jf = load_json(d, f"e11_{tag}_free_{band}_K{K}.json")
                if jf is not None:
                    free[(tag, band, K)] = (sum(x[2] for x in jf["free"]), len(jf["free"]))

    print("\n== q_f(唯一保距步上的单步正确率)==")
    print(f"{'arm':5s} {'band':5s}" + "".join(f"{'K'+str(k):>18s}" for k in (1, 2, 3, 4)))
    for tag in tags:
        for band in BANDS:
            cells = []
            for K in (1, 2, 3, 4):
                v = qf.get((tag, band, K))
                cells.append(f"{v[0]:5d}/{v[1]:<5d} {v[0]/v[1]:6.2%}" if v else f"{'-':>18s}")
            print(f"{tag:5s} {band:5s}" + "".join(f"{c:>18s}" for c in cells))

    print("\n== 分母核对(预注册 §5.1 预数)==")
    for band in BANDS:
        v = qf.get(("A", band, 1))
        exp = EXPECT_N[band]
        if v:
            flag = "OK" if v[1] == exp else f"⚠ 预数 {exp},实到 {v[1]}(总体漂了,先解释再判)"
            print(f"  {band:5s} n={v[1]:<5d} {flag}")
        else:
            print(f"  {band:5s} 缺 A/K1")

    print("\n== 主判读:深带 K=1 → K=%d(配对)" % args.primary_k)
    k0, k1 = 1, args.primary_k
    a0 = load_json(d, f"e11_A_qf_deep_K{k0}.json")
    a1 = load_json(d, f"e11_A_qf_deep_K{k1}.json")
    if a0 and a1:
        pairs, miss = pair_rows(a0["rows"], a1["rows"])
        print(f"  配对状态 {len(pairs)}(缺失 K1 独有 {miss[0]} / K{k1} 独有 {miss[1]})")
        b, c = paired_report(f"K{k0}→K{k1}", pairs, k0, k1)
        g = per_problem(pairs)
        win = sum(1 for s, (x0, n0, x1, n1) in g.items() if x1 / n1 > x0 / n0)
        lose = sum(1 for s, (x0, n0, x1, n1) in g.items() if x1 / n1 < x0 / n0)
        tie = len(g) - win - lose
        print(f"  按题聚合({len(g)} 题):变好 {win} / 变差 {lose} / 持平 {tie};"
              f"符号检验 p = {sign_test(win, lose):.3g}")
        # 状态级与题级结论是否同向
        ssign = "↑" if c > b else ("↓" if b > c else "=")
        psign = "↑" if win > lose else ("↓" if lose > win else "=")
        print(f"  方向:状态级 {ssign} / 题级 {psign} "
              f"{'(同向)' if ssign == psign else '(不一致:以题级为准,状态级会因同题多状态虚高)'}")
    else:
        print("  缺 A 的 K1 或 K%d 的 qf 落盘" % k1)

    print("\n== 单调性 ==")
    for scope, ks in (("K∈{1,2,3}(对照+训练范围)", (1, 2, 3)),
                      ("K∈{1,2,3,4}(含外推点)", (1, 2, 3, 4))):
        vs = [qf.get(("A", "deep", K)) for K in ks]
        if any(v is None for v in vs):
            miss = [K for K, v in zip(ks, vs) if v is None]
            print(f"  {scope}:缺 K={miss} ⇒ 按 P2 该读数失败,不静默少点")
            continue
        r = [v[0] / v[1] for v in vs]
        mono = all(x <= y for x, y in zip(r, r[1:]))
        print(f"  {scope}: {[round(x, 4) for x in r]} → 单调不减:{'是' if mono else '否'}")

    print("\n== G1 配方一致(A 装结构 vs C 无结构,同 6ep)==")
    for band in BANDS:
        x = qf.get(("A", band, 1))
        y = qf.get(("C", band, 1))
        if x and y:
            dd = 100 * (x[0] / x[1] - y[0] / y[1])
            mark = ""
            if band == "deep":
                mark = "  ← 冻结判据(≤1.5pp)" + (" PASS" if abs(dd) <= 1.5 else " FAIL")
            print(f"  {band:5s} A(K=1) {x[0]}/{x[1]} vs C {y[0]}/{y[1]}  Δ={dd:+.2f}pp{mark}")
    fa = free.get(("A", "deep", 1))
    fc = free.get(("C", "deep", 1))
    if fa and fc:
        dd = fa[0] - fc[0]
        print(f"  自由运行深带:A {fa[0]}/{fa[1]} vs C {fc[0]}/{fc[1]}  Δ={dd:+d} 题"
              f"(冻结判据 ≤4 题){' PASS' if abs(dd) <= 4 else ' FAIL'}")

    print("\n== 算力对照(A 6ep+循环@K  vs  B 12ep 无循环)==")
    for K in (2, 3):
        x = qf.get(("A", "deep", K))
        y = qf.get(("B", "deep", 1))
        z = qf.get(("C", "deep", 1))
        if x and y and z:
            print(f"  A(K={K}) {x[0]}/{x[1]}={x[0]/x[1]:.4f} | B {y[0]}/{y[1]}={y[0]/y[1]:.4f} "
                  f"| C {z[0]}/{z[1]}={z[0]/z[1]:.4f}  "
                  f"Δ(A-B)={100*(x[0]/x[1]-y[0]/y[1]):+.2f}pp  "
                  f"Δ(B-C)={100*(y[0]/y[1]-z[0]/z[1]):+.2f}pp")
    print("  注:跨臂是不同权重 ⇒ 只能报 Δpp 与题级分布,不能配对;方向按预注册 §5.5 的冻结措辞写。")

    print("\n== G2 门 ==")
    s = load_json(d, "e11_A_summary.json")
    if s and s.get("gate"):
        g = s["gate"]
        print(f"  abs_mean={g['abs_mean']:.4f} (>0.02 才算开) frac|g|>0.1={g['frac_abs_gt_0.1']:.3f}")
        if g["abs_mean"] <= 0.02:
            print("  ⇒ 只能写「门未开/机制未激活」,不得写「循环深度无效」;K 曲线照报。")
    else:
        print("  缺 e11_A_summary.json 的 gate")


if __name__ == "__main__":
    main()
