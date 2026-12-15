# -*- coding: utf-8 -*-
"""v6 数据缩放第三点(F0@8762×12ep)结果分析:三种子合并 + 与 2502/463 锚点比较。
运行前提:out/v6_seed{S}_eval.json 已回传(fetch_chunks 拉回)。
"""
import json
import sys
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(r"C:/MyData/Development/ZCode/harp-llm")
SEEDS = ["20261113", "20261114", "20261115"]


def FE(a, b, c, d):
    return fisher_exact([[a, b], [c, d]], alternative="two-sided")[1]


def load_eval(p):
    return json.load(open(p, encoding="utf-8"))


def count(e, sp):
    d = e["eval"][sp]
    fam = d["per_family"]
    ko = sum(f["ok"] for f in fam.values())
    no = sum(f["n"] for f in fam.values())
    k = round(d["success"] * d["n"])
    assert (ko, no) == (k, d["n"]), f"per_family mismatch {sp}"
    return k, d["n"], fam


def main():
    v6 = {}
    for s in SEEDS:
        p = ROOT / f"out/v6_seed{s}_eval.json"
        if not p.exists():
            print(f"[missing] {p}")
            continue
        v6[s] = load_eval(p)
    if not v6:
        print("无任何 v6 eval 回传")
        return 1
    avail = sorted(v6)
    print(f"(可用种子: {avail})")

    print("=" * 72)
    print("A. v6 逐种子读数")
    for s in avail:
        e = v6[s]
        line = f"  {s}: "
        for sp in ["iid_val", "iid_test", "ood_comp", "counterfactual"]:
            k, n, fam = count(e, sp)
            line += f"{sp}={k}/{n} "
        print(line)
        of = count(e, "ood_comp")[2]
        print("    ood 逐族: " + " ".join(
            f"{f}:{v['ok']}/{v['n']}" for f, v in sorted(of.items())))
        pr = [(x["ep"], x["probe"]["ood_comp"]) for x in e["probe"]
              if x.get("probe")]
        print("    探针 ood 曲线:", pr)

    print("=" * 72)
    print("B. 三种子合并 vs 锚点")
    mg = {}
    for sp in ["ood_comp", "iid_test", "counterfactual", "iid_val"]:
        ks = [count(v6[s], sp)[0] for s in avail]
        ns = [count(v6[s], sp)[1] for s in avail]
        mg[sp] = (sum(ks), sum(ns), ks)
        print(f"  {sp}: {sum(ks)}/{sum(ns)} = {sum(ks)/sum(ns):.4f}  "
              f"逐种子 {ks}")
    of = [0, 0]
    for s in avail:
        fam = count(v6[s], "ood_comp")[2]
        for f, v in fam.items():
            pass
    fams = {}
    for s in avail:
        for f, v in count(v6[s], "ood_comp")[2].items():
            a = fams.setdefault(f, [0, 0])
            a[0] += v["ok"]; a[1] += v["n"]
    for f, (k, n) in sorted(fams.items()):
        print(f"  合并 ood {f}: {k}/{n} = {k/n:.3f}")

    # 锚点(v4 签发口径, verify_v5 已复核)
    A = {"ood_comp": 68, "iid_test": 93, "counterfactual": 42}
    A_n = {"ood_comp": 144, "iid_test": 114, "counterfactual": 72}
    print()
    print("  vs F0@2502(三种子合并, v5 签发口径):")
    for sp in ["ood_comp", "iid_test", "counterfactual"]:
        k, n, _ = mg[sp]
        p = FE(k, n - k, A[sp], A_n[sp] - A[sp])
        print(f"    {sp}: {k}/{n} vs {A[sp]}/{A_n[sp]}  Fisher 双侧 p={p:.3g}")
    # 方向一致性(逐种子配对 v5)
    v5_per_seed_ood = {"20261113": 24, "20261114": 20, "20261115": 24}
    v6_ks = mg["ood_comp"][2]  # 与 avail 同序
    wins = sum(1 for s, k in zip(avail, v6_ks) if k > v5_per_seed_ood[s])
    ties = sum(1 for s, k in zip(avail, v6_ks) if k == v5_per_seed_ood[s])
    print(f"    逐种子配对(v6 > v5): {wins}/{len(avail)} 胜, {ties} 平")
    # 463 锚点
    p463 = FE(mg["ood_comp"][0], mg["ood_comp"][1] - mg["ood_comp"][0],
              8, 40)
    print(f"    vs 463@66ep(8/48): p={p463:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
