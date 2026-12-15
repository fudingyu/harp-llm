# -*- coding: utf-8 -*-
"""D 系三臂读数聚合（对照 PREREGISTRATION-v5.md §9 冻结判据）。

用法: python collect_d.py d_r64 [d_cur d_lr4 ...]
每臂读: out_$ARM/seed*/F0/eval.json（自由: T4 comp/ood_comp/cf/iid）
        out_${ARM}_extra/extra_len640.json（自由 ood_len-T1@640）
        out_${ARM}_extra/extra_style.json（style-T1）
        out_${ARM}_rollout_$S/filter_actions.json（协议 ood_len/comp-T1）
基线 = 签发 v8（PREREG §9）; Fisher 双侧=超几何 sum-of-probabilities。
"""
import json
import math
import sys

V8 = {"t4": 13, "t4_n": 60, "plen": 120, "plen_n": 150, "pcomp": 30,
      "pcomp_n": 48, "flen": 42, "flen_n": 150, "style": 197, "style_n": 216,
      "cf": 45, "cf_n": 72, "fcomp": 63, "fcomp_n": 144}
SEEDS = ["20261113", "20261114", "20261115"]


def fisher2(a, b, c, d):
    """双侧 Fisher（超几何 sum-of-probabilities,与项目口径一致）。
    表: [[a,b],[c,d]]。"""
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


def jload(path):
    try:
        return json.load(open(path, encoding="utf-8")), None
    except Exception as e:
        return None, str(e)[:60]


def arm(name):
    o = {}
    # 1) eval.json（自由: per_family）
    t4 = cf = fcomp = iidt = 0
    per_seed = {}
    for s in SEEDS:
        ev, err = jload(f"out_{name}/seed{s}/F0/eval.json")
        if ev is None:
            per_seed[s] = f"eval.json MISSING ({err})"
            continue
        e = ev["eval"]["ood_comp"]["per_family"]
        t4 += e["T4"]["ok"]
        fcomp += sum(v["ok"] for v in e.values())
        cf += sum(v["ok"] for v in
                  ev["eval"]["counterfactual"]["per_family"].values())
        iidt += ev["eval"]["iid_test"]["success"] * \
            ev["eval"]["iid_test"]["n"]
        per_seed[s] = (f"T4 {e['T4']['ok']}/{e['T4']['n']} "
                       f"comp {sum(v['ok'] for v in e.values())}/"
                       f"{sum(v['n'] for v in e.values())}")
    o["free_T4_comp"] = (t4, V8["t4_n"], V8["t4"])
    o["free_ood_comp"] = (fcomp, V8["fcomp_n"], V8["fcomp"])
    o["cf"] = (cf, V8["cf_n"], V8["cf"])
    o["iid_test_sum"] = round(iidt)
    o["per_seed_eval"] = per_seed
    # 2) extra_len640 / extra_style（per_family T1 口径,兼容过滤/未过滤两种文件）
    for key, fn, sp in (("free_ood_len_640", "extra_len640.json", "ood_len"),
                        ("style_T1", "extra_style.json", "ood_style")):
        g, err = jload(f"out_{name}_extra/{fn}")
        if g is None:
            o[key] = ("MISSING", err)
            continue
        tot = n = 0
        for s in g:
            pf = g[s].get(sp, {}).get("per_family", {})
            t1 = pf.get("T1")
            if t1 is None:                    # 过滤版文件: family 已只剩 T1
                tot += g[s][sp]["ok"]
                n += g[s][sp]["n"]
            else:                             # "a/b" 字符串格式
                a, b = t1.split("/")
                tot += int(a)
                n += int(b)
        o[key] = (tot, n)
    # 3) rollouts（协议）
    pl = pc = 0
    ro_missing = []
    for s in SEEDS:
        d, err = jload(f"out_{name}_rollout_{s}/filter_actions.json")
        if d is None:
            ro_missing.append(f"{s}:{err}")
            continue
        pl += d.get("__ood_len", {}).get("ok", 0)
        pc += d.get("__ood_comp", {}).get("ok", 0)
    o["protocol_ood_len"] = (pl, V8["plen_n"], V8["plen"])
    o["protocol_comp_T1"] = (pc, V8["pcomp_n"], V8["pcomp"])
    if ro_missing:
        o["rollout_missing"] = ro_missing
    return o


def show(name):
    o = arm(name)
    print(f"\n===== {name} =====")
    for k, v in o.items():
        print(f"  {k}: {v}")
    # 判据（PREREG §9）
    t4 = o["free_T4_comp"][0]
    p_t4 = fisher2(t4, V8["t4_n"] - t4, V8["t4"], V8["t4_n"] - V8["t4"])
    rec = "PASS" if (t4 >= 16 and p_t4 < 0.05) else (
        "PARTIAL" if (t4 >= 14 and p_t4 < 0.05) else "FAIL")
    print(f"  [GATE] T4 {t4}/60 vs v8 13/60 p={p_t4:.4f} -> primary {rec}")
    checks = []
    if isinstance(o["protocol_ood_len"][0], int):
        pl = o["protocol_ood_len"][0]
        checks.append(("plen>=110", pl, pl >= 110))
    if isinstance(o["protocol_comp_T1"][0], int):
        pc = o["protocol_comp_T1"][0]
        checks.append(("pcomp>=27", pc, pc >= 27))
    st = o.get("style_T1")
    if isinstance(st, tuple) and isinstance(st[0], int):
        checks.append(("style>=190", st[0], st[0] >= 190))
    if isinstance(o["cf"][0], int):
        checks.append(("cf>=40", o["cf"][0], o["cf"][0] >= 40))
    for nm, val, okk in checks:
        print(f"  [REG] {nm}: {val} -> {'PASS' if okk else 'FAIL'}")


if __name__ == "__main__":
    for a in (sys.argv[1:] or ["d_r64", "d_cur", "d_lr4"]):
        show(a)
