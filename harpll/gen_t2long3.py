# -*- coding: utf-8 -*-
"""M 轮数据:41–50 步**训练**题(与冻结评测集 ood_len3 严格隔离)。

动机(L 轮结论):深带覆盖 0.46 未达 0.65,根因是**训练集里没有 ≥41 步的源题**
——后缀截断只能产生更短的题,所以 B 的数据最长远到 40。
本脚本用与 ood_len3 **不同的 seed 与 param_hash** 生成训练题,
之后可用 gen_b_suffix 截断放大,并在其上做 A* 全轨迹 SFT。

**隔离保证**:与 data/pilot_v8 / t2long / t2long2 / ood_len2 / ood_len3 全量 dedup;
split_role 写 "train"。

用法(VPS,CPU 即可):
  python -m harpll.gen_t2long3 --out data/t2long3 --n 120
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from . import t1_path
from .gen import build_record

# 41–50 的可行桶(与 gen_ood3 同参,但 split=train、seed 不同)
SPEC = {
    "T1-gate-01": (50, [{"grid": [22, 24], "path_len": [41, 50],
                         "n_obs": [2, 8]}]),
    "T1-rooms-01": (40, [{"grid": [16, 19], "goal_man": [30, 34],
                          "detour": [2, 14], "n_obs": [14, 26],
                          "kmax": 5}]),
    "T1-corridor-01": (20, [{"grid": [17, 20], "goal_man": [31, 34],
                             "detour": [2, 16], "n_obs": [20, 40],
                             "kmax": 7}]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/t2long3")
    ap.add_argument("--dedup", default="data/pilot_v8,data/t2long,data/t2long2,"
                                       "data/ood_len2,data/ood_len3")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--tries", type=int, default=200000)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    used = set()
    for d in args.dedup.split(","):
        p = os.path.join(d, "samples.jsonl")
        if not os.path.exists(p):
            print(f"[m3] skip {p}", flush=True)
            continue
        n0 = len(used)
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r["family"] == "T1":
                used.add(("T1", r["struct_id"]["param_hash"]))
        print(f"[m3] dedup {d}: +{len(used) - n0}", flush=True)

    recs = []
    for tid, (target, buckets) in SPEC.items():
        made, tries = 0, 0
        while made < target and tries < args.tries:
            tries += 1
            b = buckets[tries % len(buckets)]
            try:
                out = t1_path.gen(tid, rng, b)
            except Exception:
                continue
            L = out["complexity"]["path_len"]
            if L is None or not (41 <= L <= 50):
                continue
            h = t1_path.to_structure(tid, out["params"],
                                     out["complexity"]).param_hash()
            if ("T1", h) in used:
                continue
            used.add(("T1", h))
            rec = build_record("T1", tid, out, len(recs), "plain", "train",
                               rng, meta_extra={"m3": "41-50"})
            sid = f"T1-M3-{len(recs):05d}"
            rec["sample_id"] = sid
            rec["pair_group"] = sid
            recs.append(rec)
            made += 1
            if made % 10 == 0:
                print(f"  {tid}: {made}/{target} (tries={tries})",
                      flush=True)
        print(f"[m3] {tid}: {made}/{target} tries={tries}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hist = dict(sorted(Counter(len(r["answer"]["actions"])
                               for r in recs).items()))
    json.dump({"n": len(recs), "length_hist": hist, "seed": args.seed,
               "dedup": args.dedup, "spec": "41-50 train"},
              open(os.path.join(args.out, "manifest.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[m3] {args.out}: n={len(recs)} hist={hist}", flush=True)


if __name__ == "__main__":
    main()
