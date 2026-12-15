# -*- coding: utf-8 -*-
"""Stage 0 判定器:读 out_s0/*.json,输出双口径/跨 seed/温度/BFS 前缀报告。

用法(VPS): python vps_local/collect_s0.py
"""
import glob
import json
import math
import os

D = "out_s0"
SEEDS = ["20261113", "20261114", "20261115"]


def load(seed, temp="1.0"):
    p = f"{D}/s0_s{seed[-2:]}_T{temp}.json"
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0

    def rank(a):
        idx = sorted(range(n), key=lambda i: a[i])
        r = [0] * n
        for j, i in enumerate(idx):
            r[i] = j
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = (sum((x - mx) ** 2 for x in rx) * sum((y - my) ** 2 for y in ry)) ** .5
    return num / den if den else 0.0


def curve_union_of(d):
    """答案行优先;答案行错但步骤全程最优(bad=0)时按步骤反推。"""
    n = d["k"]
    probs = d["problems"]
    cs = []
    for p in probs:
        extra = sum(1 for s in p["samples"]
                    if (not s["ok"]) and s["bad"] == 0)
        cs.append(p["c"] + extra)
    return {str(k): round(sum(pass_at_k(n, c, k) for c in cs) / len(cs), 4)
            for k in KS if k <= n}


def curve_of(d, key="c"):
    """按每题 c 重算 pass@k(兼容旧 JSON 的错误逐样本聚合)。"""
    n = d["k"]
    probs = d["problems"]
    return {str(k): round(sum(pass_at_k(n, p[key], k) for p in probs)
                          / len(probs), 4)
            for k in KS if k <= n}


def pass_at_k(n, c, k):
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


KS = [1, 2, 4, 8, 16, 32, 64]


def main():
    print("== aggregate (fixed vs old) ==")
    for s in SEEDS:
        temps = ["1.0", "0.85", "0.7"] if s == "20261113" else ["1.0"]
        for t in temps:
            d = load(s, t)
            if not d:
                print(f"s{s} T={t}: MISSING")
                continue
            pk = curve_of(d, "c")
            pko = curve_of(d, "c_old")
            pku = curve_union_of(d)
            marks = d["ans_marks"]
            print(f"s{s} T={t}: pass@1 {pk.get('1')} (old {pko.get('1')}) "
                  f"pass@64 {pk.get('64')} (union {pku.get('64')}) "
                  f"greedy {d['greedy_acc']} "
                  f"marks(semi/full/none)={marks.get('1',0)}/"
                  f"{marks.get('2',0)}/{marks.get('0',0)}")

    # 跨 seed 并集(修正口径,T=1.0)
    ds = {s: load(s, "1.0") for s in SEEDS}
    if all(ds.values()):
        ids = [p["sample_id"] for p in ds[SEEDS[0]]["problems"]]
        rows = {s: {p["sample_id"]: p for p in ds[s]["problems"]}
                for s in SEEDS}
        g_union = samp_union = uni_union = 0
        s13_c0 = []
        s13_c0_covered = 0
        for i in ids:
            g = [rows[s][i]["greedy_ok"] for s in SEEDS]
            c = [rows[s][i]["c"] for s in SEEDS]
            cu = [rows[s][i]["c"] + sum(
                1 for x in rows[s][i]["samples"]
                if (not x["ok"]) and x["bad"] == 0) for s in SEEDS]
            g_union += int(any(g))
            samp_union += int(any(c))
            uni_union += int(any(cu))
            if rows[SEEDS[0]][i]["c"] == 0:
                s13_c0.append(i)
                s13_c0_covered += int(any(cu[1:]))
        print(f"\n[cross-seed] greedy union {g_union}/{len(ids)}; "
              f"sampling(c>0) union {samp_union}/{len(ids)}; "
              f"step-union {uni_union}/{len(ids)}")
        print(f"[cross-seed] s13 c=0: {len(s13_c0)}, "
              f"covered by s14/s15(step): {s13_c0_covered}")
        per = {s: sum(1 for i in ids if rows[s][i]["c"] > 0) for s in SEEDS}
        peru = {s: sum(1 for i in ids
                        if rows[s][i]["c"] + sum(
                            1 for x in rows[s][i]["samples"]
                            if (not x["ok"]) and x["bad"] == 0) > 0)
                for s in SEEDS}
        perg = {s: sum(1 for i in ids if rows[s][i]["greedy_ok"]) for s in SEEDS}
        print(f"[cross-seed] per-seed sampling solved {per}; "
              f"step-union {peru}; greedy {perg}")

        # 长度相关(修正)
        cs = [rows[SEEDS[0]][i]["c"] for i in ids]
        Ls = [rows[SEEDS[0]][i]["T_opt"] for i in ids]
        print(f"[length] s13 c~T_opt spearman={spearman(cs, Ls):.3f}")
        # c=0 前缀可修复性
        c0 = [rows[SEEDS[0]][i] for i in ids
              if rows[SEEDS[0]][i]["c"] == 0]
        if c0:
            mp = sorted(p["max_pref"] for p in c0)
            print(f"[prefix] s13 c=0 n={len(c0)} max_pref median="
                  f"{mp[len(mp)//2]}, max={max(mp)}, "
                  f">=5:{sum(1 for x in mp if x>=5)}")
            print("  c=0 detail:", [(p["sample_id"], p["T_opt"],
                                     p["max_pref"], p["greedy_pref"])
                                    for p in c0])

    # 温度对比(s13)
    d1 = load("20261113", "1.0")
    d07 = load("20261113", "0.7")
    d85 = load("20261113", "0.85")
    if d1 and d07 and d85:
        print("\n[temp] s13 pass@64: T1.0={} T0.85={} T0.7={}".format(
            curve_of(d1).get("64"), curve_of(d85).get("64"),
            curve_of(d07).get("64")))
        print("[temp] s13 greedy: T1.0={} T0.85={} T0.7={}".format(
            d1["greedy_acc"], d85["greedy_acc"], d07["greedy_acc"]))

    # G0
    if all(ds.values()):
        best = max(curve_of(ds[s]).get("64", 0) for s in SEEDS)
        g_union = sum(1 for i in ids
                      if any(rows[s][i]["greedy_ok"] for s in SEEDS))
        samp_union = sum(1 for i in ids
                         if any(rows[s][i]["c"] > 0 for s in SEEDS))
        uni_union = sum(1 for i in ids
                        if any(rows[s][i]["c"] + sum(
                            1 for x in rows[s][i]["samples"]
                            if (not x["ok"]) and x["bad"] == 0) > 0
                            for s in SEEDS))
        single_step = max(sum(1 for p in ds[s]["problems"]
                              if p["c"] + sum(
                                  1 for x in p["samples"]
                                  if (not x["ok"]) and x["bad"] == 0) > 0)
                          for s in SEEDS)
        t07 = curve_union_of(d07).get("64", 0) if d07 else 0
        if single_step >= 43:
            verdict = "G0_STEPFIX"
        elif uni_union >= 43 or g_union >= 43 or samp_union >= 43:
            verdict = "G0_ENSEMBLE"
        elif t07 >= 0.86:
            verdict = "G0_TEMP"
        else:
            verdict = "G0_STAGE1A"
        print(f"\n[G0] union_greedy={g_union}/50 union_sampling="
              f"{samp_union}/50 union_step={uni_union}/50 "
              f"best_single_step={single_step}/50 "
              f"best_single_pass@64={best} T0.7_step_pass@64={t07} "
              f"-> {verdict}")
        open(f"{D}/S0_VERDICT", "w").write(verdict)


if __name__ == "__main__":
    main()
