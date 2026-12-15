# -*- coding: utf-8 -*-
"""统计汇总(规范 §9.2 预注册方案的执行层)。

输入: run_matrix 产出的 matrix_raw.json / 各 seed 目录的 eval.json
输出: aggregate.md + aggregate.json

统计口径:
- 每条件×切分: 跨种子 mean±sd;模板聚类 bootstrap 95% CI(按 template_id 重采样)
- 配对差分(同种子): B1−B0 / B3−B0 / B3−B2 / B1−C1,主指标=组合 OOD 宏平均
- 主检验: Holm 校正(4 个对比),配对 t 检验(种子数少,另报逐种子差分)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

PRIMARY_CONTRASTS = ["B1-B0", "B3-B0", "B3-B2", "B1-C1",
                     # v3(ALGORITHM-DIRECTIONS §8):主检验=B3c−B0c,其余为归因参照
                     "B3c-B0c", "B0c-B0", "B3c-B3", "B3c-B0"]
PRIMARY_SPLIT = "ood_comp"   # 预注册主指标:组合 OOD 宏平均
SPLITS = ["train_sample", "iid_val", "iid_test", "ood_comp", "ood_len",
          "ood_style", "ood_domain"]


def load_matrix(matrix_dir: str) -> dict:
    """读取所有 seed*/cond*/eval.json。返回 {(cond, seed): eval_dict}。"""
    out = {}
    for seed_dir in sorted(os.listdir(matrix_dir)):
        if not seed_dir.startswith("seed"):
            continue
        seed = int(seed_dir[4:])
        sd = os.path.join(matrix_dir, seed_dir)
        if not os.path.isdir(sd):
            continue
        for cond_dir in sorted(os.listdir(sd)):
            ej = os.path.join(sd, cond_dir, "eval.json")
            if os.path.exists(ej):
                out[(cond_dir, seed)] = json.load(open(ej, encoding="utf-8"))
    return out


def macro_success(ev: dict, split: str) -> float:
    """任务族宏平均(规范 §9.1 主指标口径)。"""
    pf = ev["eval"].get(split, {}).get("per_family", {})
    if not pf:
        return float("nan")
    return float(np.mean(list(pf.values())))


def cluster_bootstrap_ci(detail_rows: list, metric_fn, b=500, seed=0):
    """按 template_id 聚类 bootstrap(规范 §9.2:以 template 为聚类单元)。"""
    rng = np.random.default_rng(seed)
    tpls = {}
    for r in detail_rows:
        tpls.setdefault(r["template_id"], []).append(r["ok"])
    keys = list(tpls.keys())
    if not keys:
        return None, None
    stats = []
    for _ in range(b):
        pick = rng.choice(keys, size=len(keys), replace=True)
        vals = [v for k in pick for v in tpls[k]]
        stats.append(np.mean(vals))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def holm(pvals: dict) -> dict:
    """Holm 逐步下降校正。"""
    order = sorted(pvals, key=lambda k: pvals[k])
    m = len(order)
    out, prev = {}, 0.0
    for rank, k in enumerate(order):
        adj = min(1.0, max(prev, (m - rank) * pvals[k]))
        out[k] = adj
        prev = adj
    return out


def paired_t(xs, ys):
    """配对 t 检验(双侧)。xs/ys: 逐种子指标。"""
    d = np.array(xs) - np.array(ys)
    n = len(d)
    if n < 2:
        return float("nan"), float("nan")
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) + 1e-12
    t = mean / (sd / np.sqrt(n))
    # 双侧 p(正态近似;种子少时报告为近似)
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
    return mean, p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="out/matrix_v1")
    ap.add_argument("--data", default="out/pilot_v2")
    args = ap.parse_args(argv)

    matrix = load_matrix(args.matrix)
    if not matrix:
        print("!! 无 eval.json,先跑 run_matrix")
        return
    conds = sorted({c for c, _ in matrix})
    seeds = sorted({s for _, s in matrix})

    # ---- 1. 每条件×切分汇总(跨种子) ----
    table = {}
    for cond in conds:
        for split in SPLITS:
            vals = []
            for (c, s) in matrix:
                if c != cond or split not in matrix[(c, s)]["eval"]:
                    continue
                vals.append(macro_success(matrix[(c, s)], split))
            if vals:
                table[f"{cond}/{split}"] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                    "n_seeds": len(vals),
                    "vals": [round(v, 4) for v in vals],
                }

    # ---- 3. 配对差分(主指标 = 组合 OOD 宏平均) ----
    # 每个对比独立找配对种子(v1/v3 条件共存时各自成对;缺臂自动跳过)
    contrasts = {}
    for name in PRIMARY_CONTRASTS:
        a, b = name.split("-")
        pair_seeds = [s for s in seeds
                      if (a, s) in matrix and (b, s) in matrix]
        xs = [macro_success(matrix[(a, s)], PRIMARY_SPLIT) for s in pair_seeds]
        ys = [macro_success(matrix[(b, s)], PRIMARY_SPLIT) for s in pair_seeds]
        if not xs:
            continue
        mean_d, p = paired_t(xs, ys)
        contrasts[name] = {
            "per_seed_diff": [round(x - y, 4) for x, y in zip(xs, ys)],
            "mean_diff_pp": round(mean_d * 100, 2),
            "p_approx": round(p, 4),
            "n_seed_pairs": len(xs),
        }
    padj = holm({k: v["p_approx"] for k, v in contrasts.items()
                 if not np.isnan(v["p_approx"])})
    for k in contrasts:
        contrasts[k]["p_holm"] = round(padj.get(k, float("nan")), 4)

    # ---- 4. 反事实一致性汇总 ----
    cf_summary = {}
    for (cond, seed), ev in matrix.items():
        cfv = ev.get("counterfactual", {})
        if "skip" in cfv:
            continue
        cf_summary.setdefault(cond, []).append(cfv)

    # ---- 输出 ----
    lines = ["# HARP-LLM 实验汇总(自动生成)\n"]
    lines.append(f"种子: {seeds} | 条件: {conds} | 主指标: {PRIMARY_SPLIT} 宏平均\n")
    lines.append("## 1. 各条件 × 切分成功率(跨种子 mean±sd)\n")
    lines.append("| 条件 | " + " | ".join(SPLITS) + " |")
    lines.append("|---|" + "---|" * len(SPLITS))
    for cond in conds:
        cells = []
        for split in SPLITS:
            k = f"{cond}/{split}"
            if k in table:
                cells.append(f"{table[k]['mean']:.3f}±{table[k]['sd']:.3f}")
            else:
                cells.append("—")
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")
    lines.append("\n## 2. 主检验(组合 OOD 宏平均,配对差分,Holm 校正)\n")
    lines.append("| 对比 | 逐种子差分(pp) | 平均差(pp) | p(近似) | p(Holm) |")
    lines.append("|---|---|---|---|---|")
    for name in PRIMARY_CONTRASTS:
        if name not in contrasts:
            continue
        c = contrasts[name]
        lines.append(f"| {name} | {c['per_seed_diff']} | {c['mean_diff_pp']} | "
                     f"{c['p_approx']} | {c['p_holm']} |")
    lines.append("\n## 3. 反事实一致性\n")
    for cond, cfs in cf_summary.items():
        f_ = np.mean([c.get("应变正确率(flip)") or 0 for c in cfs])
        s_ = np.mean([c.get("不变稳定率(stable)") or 0 for c in cfs])
        lines.append(f"- {cond}: 应变正确率 {f_:.3f} / 不变稳定率 {s_:.3f} "
                     f"(n_flip={cfs[0].get('n_flip')}, n_stable={cfs[0].get('n_stable')})")

    md = "\n".join(lines)
    with open(os.path.join(args.matrix, "aggregate.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(args.matrix, "aggregate.json"), "w", encoding="utf-8") as f:
        json.dump({"table": table, "contrasts": contrasts,
                   "counterfactual": cf_summary}, f, ensure_ascii=False, indent=2)
    print(md)
    print(f"\n→ {os.path.join(args.matrix, 'aggregate.md')}")


if __name__ == "__main__":
    main()
