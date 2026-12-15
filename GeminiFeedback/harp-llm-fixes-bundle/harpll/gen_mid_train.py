# -*- coding: utf-8 -*-
"""生成**中间段(16-29 步)训练集**,补上 M50 的覆盖洞。

动机(用户审计,11-21 AB 报告 §7.1):
  > 下一步若继续长度线,**必须设计"长路径+中段保留"的配比臂**,
  > 或用课程(先中段后长段)避免挤出;单纯加性长路径已证明是交换不是免费午餐。

实测 M50 的训练覆盖:
    pilot_v8  train T1:  5-15 步
    long_train       : 30-50 步
    合起来            : 5-15 ∪ 30-50
                        ↑ 16-29 是空的 ↑

16-29 正好是 ood_len(带内)的区间。M50 带内从 0.60 掉到 0.56,
根因是这个洞 —— 不是"长题挤占容量",是**中段根本没教**。

本脚本补这份数据。网格用 10-16(pilot_v8 是 3-11,深带是 17-24),
即"比短题大、比深带小"的中间档。

用法(VPS):
  python -m harpll.gen_mid_train --out data/mid_train --n 900
"""
from __future__ import annotations

import argparse
import json
import os
import random

from . import t1_path
from .gen import build_record

# 中间段桶:网格 10-16(短题 3-11,深带 17-24 的中间档)
MID_BUCKETS = {
    "T1-corridor-01": {"grid": [10, 16], "goal_man": [8, 26],
                       "detour": [2, 12], "n_obs": [8, 30], "kmax": 5},
    "T1-rooms-01": {"grid": [10, 16], "goal_man": [8, 26],
                    "detour": [2, 12], "n_obs": [8, 30], "kmax": 5},
    # gate 用 path_len 直控(它没有 detour 桶)
    "T1-gate-01": {"grid": [12, 18], "path_len": [16, 29], "n_obs": [2, 6]},
}


def _dedup_keys(dirs):
    used = set()
    for d in dirs:
        p = os.path.join(d, "samples.jsonl")
        if not os.path.exists(p):
            continue
        n0 = len(used)
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r["family"] == "T1":
                used.add(("T1", r["struct_id"]["param_hash"]))
        print(f"[genmid] dedup {d}: +{len(used) - n0}", flush=True)
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--lo", type=int, default=16)
    ap.add_argument("--hi", type=int, default=29)
    ap.add_argument("--dedup", default="data/pilot_v8,data/long_train,data/ood_len2,data/ood_len3")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--split", default="train")
    ap.add_argument("--id-prefix", default="T1-MD")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    used = _dedup_keys([x for x in args.dedup.split(",") if x])

    tids = list(MID_BUCKETS)
    recs = []
    tries = 0
    while len(recs) < args.n and tries < 400000:
        tries += 1
        tid = tids[len(recs) % len(tids)]
        try:
            out = t1_path.gen(tid, rng, MID_BUCKETS[tid])
        except Exception:
            continue
        L = out["complexity"]["path_len"]
        if L is None or not (args.lo <= L <= args.hi):
            continue
        h = t1_path.to_structure(tid, out["params"],
                                 out["complexity"]).param_hash()
        if ("T1", h) in used:
            continue
        used.add(("T1", h))
        rec = build_record("T1", tid, out, len(recs), "plain", args.split, rng,
                           meta_extra={"midtrain": True,
                                       "len_range": [args.lo, args.hi]})
        sid = f"{args.id_prefix}-{len(recs):05d}"
        rec["sample_id"] = sid
        rec["pair_group"] = sid
        recs.append(rec)
        if len(recs) % 200 == 0:
            print(f"[genmid] {len(recs)}/{args.n} (tries={tries})", flush=True)

    if len(recs) < args.n:
        print(f"[genmid] **只造出 {len(recs)}/{args.n}**(tries={tries})",
              flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[genmid] wrote {len(recs)} -> {args.out}", flush=True)
    if recs:
        lens = sorted(r["complexity"]["path_len"] for r in recs)
        hs = sorted(r["params"]["h"] for r in recs)
        print(f"[genmid] path_len min={lens[0]} med={lens[len(lens)//2]} "
              f"max={lens[-1]}", flush=True)
        print(f"[genmid] grid_h  min={hs[0]} med={hs[len(hs)//2]} max={hs[-1]}",
              flush=True)


if __name__ == "__main__":
    main()
