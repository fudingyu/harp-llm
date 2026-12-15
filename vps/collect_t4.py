# -*- coding: utf-8 -*-
"""⑬ T4 路由 best-of-N 协议读数聚合(对照 PREREG v5 §10.7 冻结判据)。

用法: python collect_t4.py <dir>            # dir 含 bestof_s{S}_mn{MN}.json
主判据(冻结): 3 seed 合并 t4comp(60 题) pass@64 @mn220 ≥30/60 且
              Fisher 双侧 p<0.05 vs 贪心基线 13/60。
描述臂(冻结): mn448 同口径读数(截断证据: E0 T4 采样 39.4% hit_max@220)。
描述池(冻结): t4cf(24 题) pass@64。
"""
import json
import math
import sys

DIR = sys.argv[1] if len(sys.argv) > 1 else "out_t4"
SEEDS = ["20261113", "20261114", "20261115"]
BASE_GREEDY = 13  # 自由 T4 comp 贪心 v8 三种子合并(§9 更正版)


def fisher2(a, b, c, d):
    n = a + b + c + d
    r1 = a + b
    c1 = a + c
    def lg(x):
        return math.lgamma(x + 1)
    def p(k):
        return math.exp(lg(r1) + lg(n - r1) + lg(c1) + lg(n - c1)
                        - lg(n) - lg(k) - lg(r1 - k) - lg(c1 - k)
                        - lg(n - r1 - c1 + k))
    obs = p(a)
    return min(1.0, sum(p(k) for k in range(max(0, r1 + c1 - n),
                                            min(r1, c1) + 1)
                         if p(k) <= obs * (1 + 1e-9)))


def arm(tag):
    """返回 (t4comp solved 总数, 每种子明细, t4cf solved 总数)。"""
    tot = cf_tot = 0
    per = {}
    for s in SEEDS:
        f = f"{DIR}/bestof_s{s}_{tag}.json"
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:
            per[s] = f"MISSING({e})"
            continue
        c64 = d["pools"]["t4comp"]["pass_at_k"]["64"]
        solved = round(c64 * d["pools"]["t4comp"]["n_problems"])
        cf64 = d["pools"]["t4cf"]["pass_at_k"]["64"]
        cf_solved = round(cf64 * d["pools"]["t4cf"]["n_problems"])
        per[s] = (f"t4comp {solved}/{d['pools']['t4comp']['n_problems']} "
                  f"(pass@64={c64}), t4cf {cf_solved}/"
                  f"{d['pools']['t4cf']['n_problems']}")
        tot += solved
        cf_tot += cf_solved
    return tot, per, cf_tot


def main():
    for tag in ("mn220", "mn448"):
        tot, per, cf_tot = arm(tag)
        print(f"\n===== {tag} =====")
        for s, v in per.items():
            print(f"  seed{s}: {v}")
        if not isinstance(tot, int):
            continue
        p = fisher2(tot, 60 - tot, BASE_GREEDY, 60 - BASE_GREEDY)
        ok = tot >= 30 and p < 0.05
        print(f"  [T4BO] t4comp {tot}/60 vs 贪心 13/60 p={p:.4f} -> "
              f"{'PASS' if ok else 'FAIL'} (主判据 ≥30/60 且 p<0.05)")
        print(f"  [T4BO] t4cf {cf_tot}/24 (描述)")
        if tag == "mn220":
            verdict = "PASS" if ok else "FAIL"
            with open(f"{DIR}/T4_BESTOF_VERDICT", "w", encoding="utf-8") as f:
                f.write(verdict)
    print("\n[T4BO] 贪心对照: 贪心基线 13/60; ⑨⑪ 挤出的是模式非能力(⑫)")


if __name__ == "__main__":
    main()
