# -*- coding: utf-8 -*-
"""v4 ② D0 vs D1 → v5 三臂 F0/F1/F2 对比表 + Fisher 精确检验。

判据(v5 §4):F1 ood > F0(3/3 同向 + 合并 Fisher p<0.05)且 iid_test 降幅 ≤2pp;
加分:F2 ood ≥ F1 且 grokking 形态。归因纪律:plan 正确率分层(防格式奖励伪效应)。

用法:
  python -m harpll.cot_compare                    # 读 out/o1_cot_v1(v4 D0/D1)
  python -m harpll.cot_compare --root out/o1_cot_v5 --conds F0,F1,F2
"""
import json
import os
import sys
from math import comb

ROOT = "out/o1_cot_v1"
CONDS = ("D0", "D1")


def fisher_exact(a, b, c, d):
    """2x2 Fisher 精确检验(双侧,超几何)。a=组1成功 b=组1失败 c=组2成功 d=组2失败。"""
    n = a + b + c + d
    k = a + c
    r = a + b
    def hyper(x):
        return comb(r, x) * comb(n - r, k - x) / comb(n, k)
    p0 = hyper(a)
    p = sum(hyper(x) for x in range(max(0, k - (n - r)), min(r, k) + 1)
            if hyper(x) <= p0 + 1e-12)
    return min(p, 1.0)


def counts(ev):
    """合并计数(success×n → ok, n;浮点安全:round(success*n))。"""
    n = ev["n"]
    return round(ev["success"] * n), n


def main():
    args = sys.argv[1:]
    root = ROOT
    conds = CONDS
    if "--root" in args:
        root = args[args.index("--root") + 1]
    if "--conds" in args:
        conds = tuple(args[args.index("--conds") + 1].split(","))
    per_seed = {c: {} for c in conds}
    for seed_dir in sorted(os.listdir(root)):
        for c in conds:
            p = os.path.join(root, seed_dir, c, "eval.json")
            if os.path.exists(p):
                per_seed[c][seed_dir] = json.load(open(p, encoding="utf-8"))
    if not any(per_seed[c] for c in conds):
        print(f"[cot_compare] {root} 下无 eval.json")
        return
    all_sets = [set(per_seed[c]) for c in conds]
    seeds = sorted(set.intersection(*all_sets)) if all(all_sets) \
        else sorted(set().union(*all_sets))
    for seed_dir in seeds:
        have = {c: per_seed[c][seed_dir] for c in conds if seed_dir in per_seed[c]}
        print(f"=== {seed_dir} ===")
        for sp in ("iid_val", "iid_test", "ood_comp", "counterfactual"):
            if not all(sp in have[c]["eval"] for c in have):
                continue
            cells = []
            for c in have:
                d = have[c]["eval"][sp]
                extra = ""
                if d.get("plan_acc") is not None and sp == "ood_comp":
                    extra = f" plan={d['plan_acc']:.2f}"
                cells.append(f"{d['success']:.3f}{extra}")
            print(f"{sp:14s}" + "".join(f"{x:>16s}" for x in cells))
        for c in have:
            oc = have[c]["eval"].get("ood_comp", {})
            if oc.get("plan_acc") is not None:
                print(f"  {c} ood: plan_acc={oc['plan_acc']} "
                      f"pure_exec_err={oc.get('pure_exec_err')}")
        if len(have) >= 2 and conds[0] in have and conds[1] in have:
            for sp in ("ood_comp", "iid_test"):
                d = (have[conds[1]]["eval"][sp]["success"]
                     - have[conds[0]]["eval"][sp]["success"])
                print(f"  Δ({conds[1]}-{conds[0]}) {sp}: {d:+.3f}")

    # 合并 Fisher(三种子计数合并,§4 判据)
    print("\n=== 合并 Fisher(计数 = success×n 取整) ===")
    for sp in ("ood_comp", "iid_test", "counterfactual"):
        acc = {}
        for c in conds[:2]:
            oks, ns = 0, 0
            for sd in seeds:
                if sd in per_seed[c] and sp in per_seed[c][sd]["eval"]:
                    o, n = counts(per_seed[c][sd]["eval"][sp])
                    oks += o
                    ns += n
            acc[c] = (oks, ns - oks)
        if all(c in acc and acc[c][1] is not None for c in conds[:2]):
            a, b = acc[conds[0]]
            c2, d2 = acc[conds[1]]
            if (a + b) and (c2 + d2):
                p = fisher_exact(c2, d2, a, b)  # 处理臂=conds[1]
                print(f"  {sp}: {conds[0]} {a}/{a+b} vs {conds[1]} {c2}/{c2+d2} "
                      f"Fisher p={p:.4f}")
    # 方向一致性
    print("\n=== 方向一致性(逐种子 ood) ===")
    c_hi, c_lo = conds[1], conds[0]
    wins = 0
    n_seed = 0
    for sd in seeds:
        if sd in per_seed[c_hi] and sd in per_seed[c_lo] \
                and "ood_comp" in per_seed[c_hi][sd]["eval"] \
                and "ood_comp" in per_seed[c_lo][sd]["eval"]:
            d = (per_seed[c_hi][sd]["eval"]["ood_comp"]["success"]
                 - per_seed[c_lo][sd]["eval"]["ood_comp"]["success"])
            wins += int(d > 0)
            n_seed += 1
            print(f"  {sd}: Δ({c_hi}-{c_lo}) ood = {d:+.4f}")
    print(f"  同向 {wins}/{n_seed}")


if __name__ == "__main__":
    main()
