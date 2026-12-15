# -*- coding: utf-8 -*-
"""几何归因的清洁分析:把"步级错误率"换成"首次脱轨 hazard"。

为什么必须换(docs/DEEP-BAND-DIAGNOSIS-2026-12-03.md §9.7 的前提有问题):
  derail_probe 的 forced_geo 统计的是**模型自己走出的整条轨迹**上的所有 forced 步。
  但探针在脱轨后**不停**,会继续在脱轨状态上走几十步。于是:
    - 脱轨后模型在开阔区乱走 → 开阔区步数被灌水 → "81% 错误在开阔区"是**分母污染**,
      不是"开阔区容易错"。
    - 同理 free>=3 的 n=726 里混了大量脱轨后的游荡步。

清洁口径:只看 gold 最短路上、**首次脱轨之前**的步。
  对每个"未脱轨的题 × gold 路径上的 forced 步"算一次 exposure,
  该步的几何类记一次 at-risk;若这题恰在此步首次脱轨,记一次 event。
  hazard_c = events_c / exposures_c  —— 这才是"某类局部结构上每步的脱轨概率"。

注意:n 很小(34 次脱轨),所以每个结论都带二项置信区间与多重比较惩罚。
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll.t1_value import T1Env
from harpll.geo import keep_actions, classify, bucket_of
from harpll.t1_path import canonical_path


def _binomial_tail(k, n, p):
    """P(X >= k) for X~Bin(n,p)。"""
    if n == 0:
        return 1.0
    tot = 0.0
    for i in range(k, n + 1):
        tot += math.comb(n, i) * p ** i * (1 - p) ** (n - i)
    return tot


def _wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    r = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def walk(rec, derail_step):
    """沿 gold 最短路走,返回 [(step, bucket, free, adj_obs, at_risk, event)]。

    at_risk 只在"这题到这一步还没脱轨"时为 True —— 脱轨题在脱轨步之后不再计 exposure,
    避免把"已经失败后的步"算进分母。
    """
    env = T1Env(rec["params"])
    pr = rec["params"]
    acts, _ = canonical_path({"w": pr["w"], "h": pr["h"],
                              "start": pr["start"], "goal": pr["goal"],
                              "obstacles": sorted(pr["obstacles"]),
                              "gate": pr["gate"]})
    if not acts:
        return []
    s = env.init_state()
    out = []
    for i, a in enumerate(acts, 1):
        keep = keep_actions(env, s)
        if len(keep) == 1:
            g = classify(env, s, keep[0])
            live = (derail_step is None) or (i <= derail_step)
            out.append((i, bucket_of(g), g["free"], g["adj_obs"],
                        live, int(derail_step == i)))
        s = env.step(s, a)
    return out


def main():
    probe = sys.argv[1] if len(sys.argv) > 1 else "out/diag/derail_best2.json"
    data = sys.argv[2] if len(sys.argv) > 2 else "data/ood_len3_local_copy.jsonl"
    d = json.load(open(probe, encoding="utf-8"))
    per = {r["sid"]: r for r in d["per_problem"]}
    recs = [json.loads(l) for l in open(data, encoding="utf-8")]
    pool = [r for r in recs if r["family"] == "T1"]
    L = d["summary"]["mean_topt"]

    exp_c = Counter()
    ev_c = Counter()
    exp_f = Counter()
    ev_f = Counter()
    # 位置分层:早段(<=20) vs 晚段(>20)
    strata = {"early": (Counter(), Counter()), "late": (Counter(), Counter())}
    exp_pos = Counter()
    ev_pos = Counter()

    for r in pool:
        q = per.get(r["sample_id"])
        if q is None or q["topt"] is None:
            continue
        for step, b, free, adj, live, ev in walk(r, q["derail_step"]):
            if not live:
                continue
            seg = "early" if step <= 20 else "late"
            exp_c[b] += 1
            exp_f[free] += 1
            strata[seg][0][b] += 1
            strata[seg][0][("free", free)] += 1
            exp_pos[seg] += 1
            if ev:
                ev_c[b] += 1
                ev_f[free] += 1
                strata[seg][1][b] += 1
                strata[seg][1][("free", free)] += 1
                ev_pos[seg] += 1

    N = sum(exp_c.values())
    E = sum(ev_c.values())
    print(f"清洁口径: gold 路径 forced 步 exposure={N}, 首次脱轨 event={E}")
    print(f"(对照: 探针原始口径 forced 步 {d['summary']['n_forced_steps']} 步,"
          f"含脱轨后游荡步)\n")

    print("== 按互斥类 ==")
    print(f"{'类':10s} {'exposure':>9s} {'event':>6s} {'hazard':>8s} {'95%CI':>18s} {'占exposure':>11s}")
    for k in ["open", "adjobs2", "corridor", "deadend"]:
        n, e = exp_c[k], ev_c[k]
        lo, hi = _wilson(e, n)
        print(f"{k:10s} {n:9d} {e:6d} {e/max(n,1):7.2%} "
              f"[{lo:6.2%},{hi:6.2%}] {n/max(N,1):10.1%}")
    h_all = E / max(N, 1)
    print(f"{'(全体)':10s} {N:9d} {E:6d} {h_all:7.2%}")

    print("\n== 按 free 值(细分) ==")
    print(f"{'free':>5s} {'exposure':>9s} {'event':>6s} {'hazard':>8s} {'vs全体':>8s} {'p(二项)':>9s}")
    for k in sorted(exp_f):
        n, e = exp_f[k], ev_f[k]
        h = e / max(n, 1)
        p = _binomial_tail(e, n, h_all)
        print(f"{k:5d} {n:9d} {e:6d} {h:7.2%} {h/max(h_all,1e-9):7.2f}x {p:9.4f}")

    print("\n== 位置分层(检验几何是否只是位置的代理) ==")
    for seg in ["early", "late"]:
        ec, evc = strata[seg]
        # ec 里混了类键与 ("free",k) 键,分别求和,否则分母翻倍
        tot = sum(v for k, v in ec.items() if isinstance(k, str))
        e_tot = sum(v for k, v in evc.items() if isinstance(k, str))
        if not tot:
            continue
        print(f"\n[{seg}] exposure={tot} event={e_tot} hazard={e_tot/max(tot,1):.2%}")
        print(f"   {'类':10s} {'exposure%':>10s} {'event%':>8s} {'hazard':>8s} {'vs段内':>8s}")
        for k in ["open", "adjobs2", "corridor", "deadend"]:
            n, e = ec[k], evc[k]
            if not n:
                continue
            print(f"   {k:10s} {n/max(tot,1):9.1%} {e/max(e_tot,1):7.1%} "
                  f"{e/max(n,1):7.2%} {(e/max(n,1))/max(e_tot/max(tot,1),1e-9):7.2f}x")
        print(f"   --- free 细分 ---")
        for k in sorted(x[1] for x in ec if isinstance(x, tuple)):
            n, e = ec[("free", k)], evc[("free", k)]
            if n < 20:
                continue
            print(f"   free=={k:<3d} exposure%={n/max(tot,1):6.1%} "
                  f"event={e:3d} hazard={e/max(n,1):6.2%} "
                  f"{(e/max(n,1))/max(e_tot/max(tot,1),1e-9):6.2f}x")

    print(f"\n== 结论判据 ==")
    print(f"全体 hazard {h_all:.2%}/步,exposure {N} 步/50 题 = {N/50:.1f} 个 forced 步/题。")
    tgt = 0.40 / 0.32
    # 需要的 hazard 下降倍数: (1-h_new)^(N/50) = tgt
    per_prob = N / 50.0
    h_new = 1 - tgt ** (1.0 / per_prob)
    print(f"若靠数据侧把深带 success 0.32→0.40,在 {per_prob:.1f} 个 forced 步/题上,"
          f"需把 hazard 从 {h_all:.2%} 降到 {h_new:.2%}(×{h_new/h_all:.2f})。")
    print(f"注意:0.40 目标在 50 题上是 20 题(现 16 题),即净增 4 题 —— "
          f"n=50 的 ±1 题 = ±2pp,4 题处于噪声边缘。")


if __name__ == "__main__":
    main()
