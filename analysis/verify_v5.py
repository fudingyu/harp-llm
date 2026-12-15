# -*- coding: utf-8 -*-
"""v5 签发前独立复核：所有变更记录统计量从源 eval.json / train_log.json 重算。
口径：scipy.stats.fisher_exact 双侧（与签发报告 v4 口径一致），另给超几何
sum-of-probabilities 双侧对照（v5 cot_compare 实现口径）。"""
import json, math
from pathlib import Path
from scipy.stats import fisher_exact

ROOT = Path(r"C:/MyData/Development/ZCode/harp-llm")
OUT = ROOT / "out"

def hyper_two_sided(a, b, c, d):
    """Fisher 双侧（超几何 sum-of-probabilities，v5 cot_compare 口径）"""
    n = a + b + c + d
    r1, c1 = a + b, a + c
    def lg(x): return math.lgamma(x + 1)
    def p(k):  # P(X=k), k = a 方向
        return math.exp(lg(r1) + lg(n - r1) + lg(c1) + lg(n - c1)
                        - lg(n) - lg(k) - lg(r1 - k) - lg(c1 - k) - lg(n - c1 - r1 + k))
    p0 = p(a)
    tol = 1e-9
    lo, hi = max(0, r1 - (n - c1)), min(r1, c1)
    tot = 0.0
    for k in range(lo, hi + 1):
        pk = p(k)
        if pk <= p0 * (1 + tol) or abs(pk - p0) <= tol:
            tot += pk
    return tot

def FE(a, b, c, d):
    """scipy fisher_exact 双侧, [[a,b],[c,d]]"""
    _, p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    return p

def load(name):
    return json.load(open(OUT / name, encoding="utf-8"))

def split(d, s):
    e = d["eval"][s]
    return e

def oksum(d, s):
    e = split(d, s)
    return sum(f["ok"] for f in e["per_family"].values()), e["n"], e["success"]

def count(d, s):
    e = split(d, s)
    n = e["n"]; k = round(e["success"] * n)
    # 用 per_family 校验
    fam = e.get("per_family")
    if fam:
        ko, no = sum(f["ok"] for f in fam.values()), sum(f["n"] for f in fam.values())
        assert (ko, no) == (k, n), f"per_family mismatch {s}: {(ko,no)} vs {(k,n)}"
    return k, n

fails = []
def check(label, got, want, tol=0.0):
    if isinstance(want, float):
        good = abs(got - want) <= (tol or 1e-4)
    else:
        good = got == want
    tag = "OK " if good else "**MISMATCH**"
    print(f"  [{tag}] {label}: 重算={got}  记录={want}")
    if not good:
        fails.append((label, got, want))

print("=" * 70)
print("A. 各 eval.json 内部一致性 + 关键读数")
ev = {}
for nm in ["v5_stage1_s13_F0_eval.json", "v5_stage1_s13_F1_eval.json",
           "v5_stage1_s13_F2_eval.json", "v5_f0ep30_s13_eval.json",
           "v5_f0_463_s13_eval.json", "v5_f0_463ep66_s13_eval.json",
           "v5_stage1_s20261114_F0_eval.json", "v5_stage1_s20261115_F0_eval.json"]:
    d = load(nm); ev[nm] = d
    print(f"-- {nm}")
    for s in ["iid_val", "iid_test", "ood_comp", "counterfactual"]:
        k, n = count(d, s)
        print(f"   {s:14s} {k}/{n} = {k/n:.4f}", end="")
        pf = split(d, s).get("per_family")
        if pf:
            print("  " + " ".join(f"{f}:{v['ok']}/{v['n']}" for f, v in sorted(pf.items())), end="")
        pa = split(d, s).get("plan_acc")
        if pa is not None:
            pe = split(d, s).get("pure_exec_err")
            pn = split(d, s).get("per_family")
            pok = sum(v.get("plan_ok", 0) for v in pn.values())
            print(f"  plan_acc={pa:.4f}({pok}/{sum(v.get('plan_n',0) for v in pn.values())}) pure_exec_err={pe}", end="")
        print()

print()
print("  -- v4 对照（母仓 o1_cot_v1）")
v4 = {}
for sd in ["20261113", "20261114", "20261115"]:
    for c in ["D0", "D1"]:
        d = json.load(open(ROOT / f"out/o1_cot_v1/seed{sd}/{c}/eval.json", encoding="utf-8"))
        v4[(sd, c)] = d
for c in ["D0", "D1"]:
    for s in ["ood_comp", "iid_test", "counterfactual"]:
        tot = [count(v4[(sd, c)], s) for sd in ["20261113", "20261114", "20261115"]]
        k = sum(t[0] for t in tot); n = sum(t[1] for t in tot)
        print(f"   v4 {c} {s:14s} {k}/{n} = {k/n:.4f}  逐种子 {[f'{t[0]}/{t[1]}' for t in tot]}")

print()
print("=" * 70)
print("B. Stage 1 裁决（s13, 12ep）F1 vs F0 / F2 vs F0")
f0 = ev["v5_stage1_s13_F0_eval.json"]; f1 = ev["v5_stage1_s13_F1_eval.json"]; f2 = ev["v5_stage1_s13_F2_eval.json"]
F0o = count(f0, "ood_comp"); F1o = count(f1, "ood_comp"); F2o = count(f2, "ood_comp")
check("F0 ood", F0o, (24, 48)); check("F1 ood", F1o, (1, 48)); check("F2 ood", F2o, (5, 48))
p1 = FE(*F1o, 48 - F1o[0], *F0o[1:], ) if False else FE(F1o[0], F1o[1]-F1o[0], F0o[0], F0o[1]-F0o[0])
p1h = hyper_two_sided(F1o[0], F1o[1]-F1o[0], F0o[0], F0o[1]-F0o[0])
check("F1 vs F0 ood Fisher(scipy)", p1, "p<1e-6", ) if False else print(f"  F1 vs F0 ood: scipy={p1:.2e} hyper={p1h:.2e}  记录=p<1e-6")
i0 = count(f0, "iid_test"); i1 = count(f1, "iid_test")
p2 = FE(i1[0], i1[1]-i1[0], i0[0], i0[1]-i0[0])
_, p2_less = fisher_exact([[i1[0], i1[1]-i1[0]], [i0[0], i0[1]-i0[0]]], alternative="less")
_, p2_greater = fisher_exact([[i1[0], i1[1]-i1[0]], [i0[0], i0[1]-i0[0]]], alternative="greater")
print(f"  F1 vs F0 iid_test({i1[0]}/{i1[1]} vs {i0[0]}/{i0[1]}): 双侧={p2:.4f} 单侧less={p2_less:.4f} 单侧greater={p2_greater:.4f}  记录=0.0039")
p3 = FE(F2o[0], F2o[1]-F2o[0], F0o[0], F0o[1]-F0o[0])
check("F2 vs F0 ood p(scipy)", p3, 4.0e-5, 5e-6)

print()
print("=" * 70)
print("C. F1 plan 归因")
check("F1 plan_acc iid_val", split(f1, "iid_val")["plan_acc"], 0.0769)
check("F1 plan_acc iid_test", split(f1, "iid_test")["plan_acc"], 0.1579)
check("F1 plan_acc ood", split(f1, "ood_comp")["plan_acc"], 0.0)
check("F1 plan_acc cf", split(f1, "counterfactual")["plan_acc"], 0.0952)
pok = sum(split(f1, s).get("per_family") and sum(v.get("plan_ok", 0) for v in split(f1, s)["per_family"].values()) or 0 for s in ["iid_val", "iid_test", "counterfactual"])
check("F1 plan_ok 总数(iid_val+iid_test+cf)", pok, 11)
check("F1 pure_exec_err 全 0", all(split(f1, s)["pure_exec_err"] == 0.0 for s in ["iid_val", "iid_test", "ood_comp", "counterfactual"]), True)
f2pa = {s: split(f2, s).get("plan_acc") for s in ["iid_val", "iid_test", "ood_comp"]}
check("F2 plan_acc iid_val", f2pa["iid_val"], 0.0513)
check("F2 plan_acc iid_test", f2pa["iid_test"], 0.0789)
check("F2 plan_acc ood", f2pa["ood_comp"], 0.0)

print()
print("=" * 70)
print("D. 探针曲线 / 带均")
def band(name, eps):
    d = ev[name] if name in ev else json.load(open(OUT / name, encoding="utf-8"))
    pr = d["probe"]
    vals = []
    for e in pr:
        if "probe" in e and e["ep"] in eps:
            vals.append((e["ep"], e["probe"]["ood_comp"]))
    return vals
b12 = band("v5_stage1_s13_F0_eval.json", range(2, 13, 2))
print("  F0@12ep 带:", b12, " mean=", round(sum(v for _, v in b12) / len(b12), 4))
b30 = band("v5_f0ep30_s13_eval.json", range(12, 31, 2))
m30 = sum(v for _, v in b30) / len(b30)
sd30 = (sum((v - m30) ** 2 for _, v in b30) / (len(b30) - 1)) ** 0.5
print(f"  F0@30ep 带(ep12-30): {b30}")
print(f"    mean={m30:.4f} (记录 .450)  sd={sd30:.4f} (记录 .0885)  n测点={len(b30)}")
check("F0@30ep 带均", round(m30, 3), 0.450, 5e-3)
check("F0@30ep 带sd", round(sd30, 3), 0.0885, 5e-3)
check("F0@30ep 二项期望 sd", round((0.45 * 0.55 / 48) ** 0.5, 4), 0.0718, 5e-4)
p_e12_30 = FE(24, 24, 15, 33)
check("ep12(24/48) vs ep30(15/48) p", p_e12_30, 0.096, 5e-3)
worst = FE(15, 33, 18, 126)
print(f"  最差测点 15/48 vs v4 D1 18/144: scipy={worst:.4f}  记录=0.0068")
check("最差测点 vs v4 p", worst, 0.0068, 5e-4)
# 带均 .450 vs 18/144 的 p=6e-6：扫描附近整数计数找来源
print("  扫描 [k/48 vs 18/144] 哪个 k 给 p≈6e-6:")
for k in range(18, 27):
    print(f"    {k}/48: p={FE(k, 48-k, 18, 126):.2e}", end="")
print()
b463 = band("v5_f0_463_s13_eval.json", range(2, 13, 2))
m463 = sum(v for _, v in b463) / len(b463)
print(f"  F0@463@12ep 带: {b463} mean={m463:.4f} (记录 .122)")
check("F0@463 带均", round(m463, 3), 0.122, 5e-3)
b66 = json.load(open(OUT / "v5_f0_463ep66_s13_train_log.json", encoding="utf-8"))
probes66 = [(e.get("ep"), e.get("probe", {}).get("ood_comp")) for e in (b66 if isinstance(b66, list) else b66.get("probe", b66))]
probes66 = [(e, v) for e, v in probes66 if v is not None]
m66 = sum(v for _, v in probes66) / len(probes66)
print(f"  F0@463×66ep 探针({len(probes66)}个): {probes66}")
print(f"    带均={m66:.4f} (记录 .1515)")
check("66ep 带均", round(m66, 4), 0.1515, 5e-4)

print()
print("=" * 70)
print("E. 控制臂与隔离臂的跨轮比较")
o463 = count(ev["v5_f0_463_s13_eval.json"], "ood_comp")
o66 = count(ev["v5_f0_463ep66_s13_eval.json"], "ood_comp")
check("463@12ep ood", o463, (3, 48)); check("463@66ep ood", o66, (8, 48))
check("463@12ep iid_test", count(ev["v5_f0_463_s13_eval.json"], "iid_test"), (25, 38))
check("463@66ep iid_test", count(ev["v5_f0_463ep66_s13_eval.json"], "iid_test"), (28, 38))
check("463@66ep iid_val", count(ev["v5_f0_463ep66_s13_eval.json"], "iid_val"), (34, 39))
check("463@66ep cf", count(ev["v5_f0_463ep66_s13_eval.json"], "counterfactual"), (15, 24))
check("463@12ep cf", count(ev["v5_f0_463_s13_eval.json"], "counterfactual"), (15, 24))
p_a = FE(o66[0], o66[1]-o66[0], 18, 126)
check("463×66ep vs v4 D1 ood p", p_a, 0.471, 5e-3)
p_b = FE(o66[0], o66[1]-o66[0], o463[0], o463[1]-o463[0])
check("66ep vs 12ep(463) p", p_b, 0.199, 5e-3)
it66 = count(ev["v5_f0_463ep66_s13_eval.json"], "iid_test")
p_c = FE(it66[0], it66[1]-it66[0], 93, 21)
check("463×66ep iid_test vs 2502×3seed iid_test(93/114) p", p_c, 0.35, 5e-2)
p_d = FE(o463[0], o463[1]-o463[0], 18, 126)
check("463@12ep vs v4 D1 ood p", p_d, 0.293, 5e-3)
p_e = FE(25, 13, 66, 48)
check("463@12ep iid_test vs v4 D1(66/114) p", p_e, 0.448, 5e-3)
p_f = FE(15, 9, 35, 37)
check("463@12ep cf(15/24) vs v4 D1 cf(35/72) p", p_f, 0.346, 5e-3)

print()
print("=" * 70)
print("F. 三种子 F0@2502 合并 + 对 v4 D1")
s14 = ev["v5_stage1_s20261114_F0_eval.json"]; s15 = ev["v5_stage1_s20261115_F0_eval.json"]
oo = [F0o[0], count(s14, "ood_comp")[0], count(s15, "ood_comp")[0]]
ii = [count(f0, "iid_test")[0], count(s14, "iid_test")[0], count(s15, "iid_test")[0]]
cc = [count(f0, "counterfactual")[0], count(s14, "counterfactual")[0], count(s15, "counterfactual")[0]]
vv = [count(f0, "iid_val")[0], count(s14, "iid_val")[0], count(s15, "iid_val")[0]]
print(f"  ood 逐种子 {oo} → 合并 {sum(oo)}/144 = {sum(oo)/144:.4f}")
print(f"  iid_test {ii} → {sum(ii)}/114 = {sum(ii)/114:.4f}")
print(f"  cf {cc} → {sum(cc)}/72 = {sum(cc)/72:.4f}")
print(f"  iid_val {vv} → {sum(vv)}/117 = {sum(vv)/117:.4f}")
check("ood 合并", (sum(oo), 144), (68, 144))
check("iid_test 合并", (sum(ii), 114), (93, 114))
check("cf 合并", (sum(cc), 72), (42, 72))
check("iid_val 合并", (sum(vv), 117), (103, 117))
mo = sum(oo) / 3
sd3 = (sum((x - mo) ** 2 for x in oo) / 2) ** 0.5 / 48
check("种子间 sd(率)", round(sd3, 3), 0.048, 5e-3)
# per-family 合并
fams = {"T1": [0, 0], "T2": [0, 0], "T4": [0, 0]}
for d in [f0, s14, s15]:
    for f, v in split(d, "ood_comp")["per_family"].items():
        fams[f][0] += v["ok"]; fams[f][1] += v["n"]
for f, (k, n) in sorted(fams.items()):
    print(f"  合并 ood {f}: {k}/{n} = {k/n:.3f}")
check("T1 合并", tuple(fams["T1"]), (14, 48)); check("T2 合并", tuple(fams["T2"]), (32, 36)); check("T4 合并", tuple(fams["T4"]), (22, 60))
p_g = FE(sum(oo), 144 - sum(oo), 18, 126)
check("F0@2502 vs v4 D1 ood p", p_g, 1.1e-10, 3e-10)
p_h = FE(sum(ii), 114 - sum(ii), 66, 48)
check("F0@2502 vs v4 D1 iid_test p", p_h, 1.6e-4, 3e-5)
p_i = FE(sum(cc), 72 - sum(cc), 35, 37)
check("F0@2502 vs v4 D1 cf p", p_i, 0.316, 5e-3)
# 方向一致性 9/9
v4d1 = [count(v4[(sd, "D1")], "ood_comp")[0] / 48 for sd in ["20261113", "20261114", "20261115"]]
f0r = [x / 48 for x in oo]
print(f"  v4 D1 逐种子 ood {v4d1}  F0 逐种子 {f0r}  → 全胜={all(a > b for a in f0r for b in v4d1)} (记录 9/9)")
p_j = FE(15, 33, 18, 126)
print(f"  (最差单种子 20/48 vs v4 最差 4/48: p={FE(20,28,4,44):.4f})")

print()
print("=" * 70)
print("G. cot_compare 口径回归 + train loss 声明")
p_v4_scipy = FE(18, 126, 6, 138)
p_v4_hyper = hyper_two_sided(18, 126, 6, 138)
print(f"  v4 ood D1 18/144 vs D0 6/144: scipy={p_v4_scipy:.4f}  hyper={p_v4_hyper:.4f}  （双侧=0.0174，两者应一致；签发初版 0.0087 系单侧值，2026-11-18 更正）")
check("v4 ood scipy 口径", round(p_v4_scipy, 4), 0.0174, 2e-4)
check("v4 ood hyper 口径", round(p_v4_hyper, 4), 0.0174, 2e-4)
tl2 = ev["v5_stage1_s13_F2_eval.json"]["train_log_tail"][-1]["loss"]
check("F2 train loss 终值", tl2, 0.0006, 1e-4)
tl66 = ev["v5_f0_463ep66_s13_eval.json"]["train_log_tail"][-1]["loss"]
check("66ep train loss 终值", tl66, 0.0001, 5e-5)
tl30 = ev["v5_f0ep30_s13_eval.json"]["train_log_tail"][-1]["loss"]
check("F0@30ep train loss 终值", tl30, 0.0005, 1e-4)
tl12 = ev["v5_stage1_s13_F0_eval.json"]["train_log_tail"][-1]["loss"]
check("F0@12ep loss_tail(已知bug常量)", tl12, 0.0203, 1e-4)

print()
print("=" * 70)
print("H. eval.json 双份一致性（out/ 拉回件 vs out/o1_cot_v5 落盘件）")
for c in ["F0", "F1", "F2"]:
    a = load(f"v5_stage1_s13_{c}_eval.json")
    b = json.load(open(ROOT / f"out/o1_cot_v5/seed20261113/{c}/eval.json", encoding="utf-8"))
    same = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    print(f"  {c}: {'一致' if same else '**不一致**'}")

print()
print("=" * 70)
if fails:
    print(f"复核完成：{len(fails)} 处不一致 →")
    for lab, g, w in fails:
        print(f"  - {lab}: 重算={g} 记录={w}")
else:
    print("复核完成：全部统计量与变更记录一致（口径差异已逐条标注）。")
