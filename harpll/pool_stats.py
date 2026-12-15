# -*- coding: utf-8 -*-
"""从采样池算覆盖指标(pass@k / 可达题数 / 成功轨迹分布)。

与 consensus_eval 的区别:后者算"选择方法"的效果;这里算**覆盖上界**
(即使用完美选择器能到多少),用于判断"选择器还有没有空间"。

用法:
  python -m harpll.pool_stats --pool out_l/pool_ood_len3.json \
      --out out_l/stats_oodlen3.json
"""
from __future__ import annotations

import argparse
import json
import math
import os


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", default="1,2,4,8,16,32,64")
    args = ap.parse_args()

    pool = json.load(open(args.pool, encoding="utf-8"))
    ks = [int(x) for x in args.ks.split(",")]
    rows = pool["rows"]

    per = []
    for row in rows:
        trajs = row.get("trajs") or []
        n = len(trajs)
        if row.get("topt") is None or n == 0:
            per.append({"sample_id": row["sample_id"], "n": 0, "c": 0,
                        "topt": row.get("topt"), "reach": 0})
            continue
        topt = row["topt"]
        # 成功 = 到达目标 且 len == topt
        c = sum(1 for t in trajs
                if t.get("reached") and t.get("len") == topt)
        reach = sum(1 for t in trajs if t.get("reached"))
        per.append({"sample_id": row["sample_id"], "n": n, "c": c,
                    "topt": topt, "reach": reach})

    valid = [p for p in per if p["n"] > 0]
    out = {
        "pool": args.pool, "split": pool.get("split", ""),
        "k_sampled": pool.get("k"),
        "n_problems": len(valid),
        "n_with_any_success": sum(1 for p in valid if p["c"] > 0),
        "n_with_any_reach": sum(1 for p in valid if p["reach"] > 0),
        "pass_at_k": {}, "reach_rate": round(
            sum(1 for p in valid if p["reach"] > 0) / max(len(valid), 1), 4),
        "mean_c": round(sum(p["c"] for p in valid) / max(len(valid), 1), 2),
    }
    for k in ks:
        vals = []
        for p in valid:
            if p["n"] < k:
                continue
            vals.append(pass_at_k(p["n"], p["c"], k))
        if vals:
            out["pass_at_k"][str(k)] = round(sum(vals) / len(vals), 4)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[ps] {out['split']}: n={out['n_problems']} "
          f"可成功={out['n_with_any_success']} 可达={out['n_with_any_reach']} "
          f"pass@k={out['pass_at_k']}", flush=True)


if __name__ == "__main__":
    main()
