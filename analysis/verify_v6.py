# -*- coding: utf-8 -*-
"""v6 独立复核：从 eval.json/train_log 重算所有将写进账本的统计量。
用法：python analysis/verify_v6.py
容忍缺席种子（打印可用集合）。
"""
import json
import statistics
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(r"C:/MyData/Development/ZCode/harp-llm")
SEEDS = ["20261113", "20261114", "20261115"]


def FE(a, b, c, d):
    return fisher_exact([[a, b], [c, d]], alternative="two-sided")[1]


def load(p):
    return json.load(open(p, encoding="utf-8"))


def cnt(e, sp):
    d = e["eval"][sp]
    fam = d["per_family"]
    ko = sum(v["ok"] for v in fam.values())
    no = sum(v["n"] for v in fam.values())
    k = round(d["success"] * d["n"])
    assert (ko, no) == (k, d["n"]), f"per_family 不一致 {sp}"
    return k, d["n"]


def main():
    v6 = {}
    for s in SEEDS:
        p = ROOT / f"out/v6_seed{s}_eval.json"
        if p.exists():
            v6[s] = load(p)
    print(f"可用 v6 种子: {sorted(v6)}")
    v5 = {}
    for s in SEEDS:
        # v5 三种子 F0 锚点（与签发口径一致）
        fn = {  # 文件名映射: s13 存的是 v5_stage1_s13_F0_eval.json
            "20261113": "out/v5_stage1_s13_F0_eval.json",
            "20261114": "out/v5_stage1_s20261114_F0_eval.json",
            "20261115": "out/v5_stage1_s20261115_F0_eval.json"}[s]
        v5[s] = load(ROOT / fn)

    print("=" * 70)
    print("A. v6 逐种子 + 探针峰/末值")
    for s in sorted(v6):
        e = v6[s]
        row = {sp: cnt(e, sp) for sp in
               ["iid_val", "iid_test", "ood_comp", "counterfactual"]}
        pr = [(x["ep"], x["probe"]["ood_comp"]) for x in e["probe"]
              if x.get("probe")]
        peak_ep, peak = max(pr, key=lambda t: t[1])
        print(f"  {s}: " + " ".join(f"{k}={v[0]}/{v[1]}" for k, v in row.items()))
        print(f"        探针 ood {pr}  峰 ep{peak_ep}={peak}  末={pr[-1][1]}")

    print("=" * 70)
    print("B. v6 vs v5 配对比（同种子集合）")
    common = [s for s in SEEDS if s in v6]
    for sp in ["ood_comp", "iid_test", "counterfactual"]:
        a = sum(cnt(v6[s], sp)[0] for s in common)
        an = sum(cnt(v6[s], sp)[1] for s in common)
        b = sum(cnt(v5[s], sp)[0] for s in common)
        bn = sum(cnt(v5[s], sp)[1] for s in common)
        p = FE(a, an - a, b, bn - b)
        dirs = [cnt(v6[s], sp)[0] - cnt(v5[s], sp)[0] for s in common]
        print(f"  {sp}: v6 {a}/{an}={a/an:.4f} vs v5 {b}/{bn}={b/bn:.4f} "
              f"Fisher p={p:.4g}  逐种子差 {dirs}")

    print("=" * 70)
    print("C. 探针峰与 v5 带均对比")
    v6_peaks = []
    for s in sorted(v6):
        pr = [x["probe"]["ood_comp"] for x in v6[s]["probe"] if x.get("probe")]
        v6_peaks.append(max(pr))
    print(f"  v6 探针峰 {v6_peaks} (mean {statistics.mean(v6_peaks):.4f})")
    print(f"  v5@12ep 终评 .500 / v5@30ep 带均 .450")

    print("=" * 70)
    print("D. train loss 收敛 epoch（首个 loss<1e-4 的 ep）")
    for s in sorted(v6):
        tl = [x for x in v6[s]["probe"] if x.get("loss_tail") is not None]
        first = next((x["ep"] for x in tl if x["loss_tail"] < 1e-4), None)
        print(f"  {s}: 首个 ep loss<1e-4 → ep{first}; 终值 "
              f"{v6[s]['train_log_tail'][-1]['loss'] if v6[s].get('train_log_tail') else '?'}")

    print("=" * 70)
    print("E. 等步数臂（若已回传）")
    p = ROOT / "out/v6_eqsteps_seed20261113_eval.json"
    if p.exists():
        e = load(p)
        k, n = cnt(e, "ood_comp")
        print(f"  8762@4ep ood {k}/{n}={k/n:.4f} vs 2502@12ep 24/48 "
              f"p={FE(k, n-k, 24, 24):.4f}")
        pr = [(x["ep"], x["probe"]["ood_comp"]) for x in e["probe"]
              if x.get("probe")]
        print(f"  探针: {pr}")
    else:
        print("  [未回传] out/v6_eqsteps_seed20261113_eval.json")

    print("=" * 70)
    print("F. 交叉锚点（全链）")
    print("  463@347步 .125 | 463@3750步 .167 | 2502@3750步 .472 | "
          "2502@9375步 带均 .450 | v6@12680步 见上 | 等步数臂见 E")


if __name__ == "__main__":
    main()
