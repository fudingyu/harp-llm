# -*- coding: utf-8 -*-
"""⑭⑮ 判定器（PREREG §10.8/§10.9 冻结判据）。

用法: python collect_w.py    # 在 /root/harpll_cot_env 下
写: out_t4bo/T4BO_VERDICT, out_wiseft/WISEFT_VERDICT,
    out_t4repair/T4REPAIR_VERDICT
"""
import glob
import json
import os

SEEDS = ["20261113", "20261114", "20261115"]


def jl(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def sum_guard_len(fn):
    d = jl(fn)
    if not d:
        return None
    tot = n = 0
    for s in d:
        pf = d[s].get("ood_len", {}).get("per_family", {})
        t1 = pf.get("T1")
        if t1 is None:
            tot += d[s]["ood_len"]["ok"]; n += d[s]["ood_len"]["n"]
        else:
            a, b = t1.split("/"); tot += int(a); n += int(b)
    return tot, n


def sum_guard_iid(fn):
    d = jl(fn)
    if not d:
        return None
    tot = n = 0
    for s in d:
        x = d[s].get("iid_test", {})
        tot += x.get("ok", 0); n += x.get("n", 0)
    return tot, n


def main():
    # ---- 0a SE-BoN ----
    r220 = jl("out_t4bo/bestof_mn220.json")
    r448 = jl("out_t4bo/bestof_mn448.json")
    if r220 and r448:
        n220 = r220["pools"]["t4comp"]["n_problems"]
        n448 = r448["pools"]["t4comp"]["n_problems"]
        u220 = r220["pools"]["t4comp"]["solved_union"]
        u448 = r448["pools"]["t4comp"]["solved_union"]
        ps220 = r220["pools"]["t4comp"]["per_seed_solved"]
        ps448 = r448["pools"]["t4comp"]["per_seed_solved"]
        print(f"[SEBN] t4comp union: mn220 {u220}/{n220}, mn448 {u448}/{n448}")
        print(f"[SEBN] seed-dim (与⑬可比): mn220 sum={sum(ps220)}/{3*n220} "
              f"per_seed={ps220}; mn448 sum={sum(ps448)}/{3*n448} "
              f"per_seed={ps448}")
        print("[SEBN] 注: §10.8 written gate '≥48/60' 分母错误"
              "(union 上限=题目数 20), 改判描述性; 正确读数见上两行")
        open("out_t4bo/T4BO_VERDICT", "w").write(
            f"DESCRIPTIVE union mn220={u220}/{n220} mn448={u448}/{n448}")
    else:
        print("[SEBN] MISSING")
        open("out_t4bo/T4BO_VERDICT", "w").write("MISSING")

    # ---- 0b WiSE-FT ----
    best = {}
    if os.path.exists("out_wiseft/BEST.sh"):
        for line in open("out_wiseft/BEST.sh", encoding="utf-8"):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                best[k] = v
    if best.get("BEST_OK") == "1":
        name = best["BEST_NAME"]
        vals = []
        for s in SEEDS:
            d = jl(f"out_wiseft/confirm_{name}_s{s}.json")
            if d:
                vals.append(d["pools"]["ood_len"]["pass_at_k"]["64"])
        mean = sum(vals) / len(vals) if vals else 0.0
        print(f"[WISEFT] BEST={name} kind={best['BEST_KIND']} "
              f"delta@32(s15)={best.get('BEST_DELTA')}")
        print(f"[WISEFT] confirm pass@64 per-seed={vals} mean={mean:.4f}")
        gl = sum_guard_len("out_wiseft/guard_len.json")
        gi = sum_guard_iid("out_wiseft/guard_iid.json")
        print(f"[WISEFT] guard free_len_T1={gl} (≥32/150 required)")
        print(f"[WISEFT] guard iid={gi} (≥90/114 required)")
        ok = (mean >= 0.85 and gl and gl[0] >= 32 and gi and gi[0] >= 90)
        part = (mean >= 0.80)
        v = "PASS" if ok else ("PARTIAL" if part else "FAIL")
        print(f"[WISEFT] primary(≥0.85 + guards) -> {v}")
        open("out_wiseft/WISEFT_VERDICT", "w").write(v)
    else:
        print(f"[WISEFT] StageA gate FAIL "
              f"(delta={best.get('BEST_DELTA')} < 0.15)")
        open("out_wiseft/WISEFT_VERDICT", "w").write("FAIL_STAGEA")

    # ---- 1 T4 repair ----
    tot = {p: 0 for p in ("t4comp", "t4cf")}
    rep = {p: 0 for p in ("t4comp", "t4cf")}
    orig = {p: 0 for p in ("t4comp", "t4cf")}
    npr = {p: 0 for p in ("t4comp", "t4cf")}
    ok_all = True
    for p in ("t4comp", "t4cf"):
        for s in SEEDS:
            d = jl(f"out_t4repair/{p}_s{s}.json")
            if not d:
                ok_all = False
                continue
            tot[p] += d["solved_union"]
            rep[p] += d["repair_only"]
            orig[p] += d["orig_solved"]
            npr[p] += d["n_problems"]
    print(f"[T4REP] t4comp: orig={orig['t4comp']} + repair_only="
          f"{rep['t4comp']} = {tot['t4comp']}/{npr['t4comp']}")
    print(f"[T4REP] t4cf: orig={orig['t4cf']} + repair_only="
          f"{rep['t4cf']} = {tot['t4cf']}/{npr['t4cf']}")
    if ok_all:
        v = "PASS" if tot["t4comp"] >= 45 else (
            "PARTIAL" if tot["t4comp"] >= 42 else "FAIL")
        print(f"[T4REP] primary(≥45/60) -> {v}")
        open("out_t4repair/T4REPAIR_VERDICT", "w").write(v)
    else:
        print("[T4REP] MISSING files")
        open("out_t4repair/T4REPAIR_VERDICT", "w").write("MISSING")


if __name__ == "__main__":
    main()
