# -*- coding: utf-8 -*-
"""E1/E2 臂读数聚合(对照 PREREG v5 §10.3 冻结判据)。

用法: python collect_e1.py e1 [e2 ...]     # root 名 out_$NAME
读: out_$NAME/seed*/F0/eval.json + out_${NAME}_extra/extra_len640.json
    + out_${NAME}_extra/extra_style.json + out_${NAME}_rollout_$S/filter_actions.json
主判据: 协议 ood_len >=126/150 且 Fisher 双侧 p<0.05 vs 120/150
护栏: style>=200/216, cf>=43/72, T4>=10/60, iid>=90/114
"""
import json
import math
import sys

V8 = {"t4": 13, "t4_n": 60, "plen": 120, "plen_n": 150, "pcomp": 30,
      "pcomp_n": 48, "flen": 42, "flen_n": 150, "style": 197, "style_n": 216,
      "cf": 45, "cf_n": 72, "fcomp": 63, "fcomp_n": 144, "iid": 95,
      "iid_n": 114}
SEEDS = ["20261113", "20261114", "20261115"]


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


def jload(path):
    try:
        return json.load(open(path, encoding="utf-8")), None
    except Exception as e:
        return None, str(e)[:60]


def arm(name):
    o = {}
    t4 = cf = iidt = 0
    per_seed = {}
    for s in SEEDS:
        ev, err = jload(f"out_{name}/seed{s}/F0/eval.json")
        if ev is None:
            per_seed[s] = f"eval.json MISSING ({err})"
            continue
        e = ev["eval"]["ood_comp"]["per_family"]
        t4 += e["T4"]["ok"]
        cf += sum(v["ok"] for v in
                  ev["eval"]["counterfactual"]["per_family"].values())
        iidt += ev["eval"]["iid_test"]["success"] * ev["eval"]["iid_test"]["n"]
        per_seed[s] = (f"T4 {e['T4']['ok']}/{e['T4']['n']} "
                       f"comp {sum(v['ok'] for v in e.values())}/"
                       f"{sum(v['n'] for v in e.values())}")
    o["free_T4_comp"] = (t4, V8["t4_n"], V8["t4"])
    o["cf"] = (cf, V8["cf_n"], V8["cf"])
    o["iid_test_sum"] = round(iidt)
    o["per_seed_eval"] = per_seed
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
            if t1 is None:
                tot += g[s][sp]["ok"]
                n += g[s][sp]["n"]
            else:
                a, b = t1.split("/")
                tot += int(a)
                n += int(b)
        o[key] = (tot, n)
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
    verdict = "MISSING_DATA"
    if isinstance(o["protocol_ood_len"][0], int):
        pl = o["protocol_ood_len"][0]
        p_len = fisher2(pl, V8["plen_n"] - pl, V8["plen"],
                        V8["plen_n"] - V8["plen"])
        main_ok = pl >= 126 and p_len < 0.05
        print(f"  [REG] main ood_len {pl}/150 vs 120/150 p={p_len:.4f} "
              f"-> {'PASS' if main_ok else 'FAIL'}")
        checks = []
        st = o.get("style_T1")
        if isinstance(st, tuple) and isinstance(st[0], int):
            checks.append(("style>=200", st[0], st[0] >= 200))
        if isinstance(o["cf"][0], int):
            checks.append(("cf>=43", o["cf"][0], o["cf"][0] >= 43))
        if isinstance(o["free_T4_comp"][0], int):
            checks.append(("t4>=10", o["free_T4_comp"][0],
                           o["free_T4_comp"][0] >= 10))
        checks.append(("iid>=90", o["iid_test_sum"], o["iid_test_sum"] >= 90))
        guards_ok = all(ok for _, _, ok in checks)
        for nm, val, okk in checks:
            print(f"  [REG] guard {nm}: {val} -> {'PASS' if okk else 'FAIL'}")
        if main_ok and guards_ok:
            verdict = "V9_UPGRADE"
        elif main_ok:
            verdict = "RL_ZERO_SUM_EVIDENCE"
        else:
            verdict = "FAIL"
        print(f"  [VERDICT] {name}: {verdict}")
        with open(f"out_{name}_VERDICT", "w", encoding="utf-8") as f:
            f.write(verdict)
    else:
        print(f"  [VERDICT] {name}: {verdict}")


if __name__ == "__main__":
    for a in (sys.argv[1:] or ["e1"]):
        show(a)
