# -*- coding: utf-8 -*-
"""生成**长程 T1 训练集**:topt ∈ [30,50],用于检验"深带墙 = 数据分布"假说。

动机(docs/SECOND-OPINION-ASSESSMENT §25):
  实测训练集 topt ∈ [5,15](中位 10,max 15),深带 ood_len3 topt ∈ [41,48]。
  **训练集里没有任何一题超过 20 步**,深带整体位于支撑外 2.7 倍处。
  §25.5 提出的唯一检验:造一份长程训练集,从基座训,看深带是否跳。

  **关键设计:同时造"大网格+短路径"作为第二对照**,
  因为 §25 发现网格与长度完全共线(训练 7×7 → 深带 20×20)。
  只有把两者拆开,才能回答"墙是长度还是网格"。

四个输出(全部 train 角色,1500 题):
  long_path : 大网格 + 长路径(topt 30-50)   <- 若深带跳,说明长度是关键
  big_short : 大网格 + 短路径(topt 5-15)    <- 若深带跳,说明网格是关键
  (对照:现有 pilot_v8 = 小网格 + 短路径)

用法(VPS):
  python -m harpll.gen_long_train --out data/long_train --n 1500
  python -m harpll.gen_long_train --out data/bigshort_train --n 1500 --big-short
"""
from __future__ import annotations

import argparse
import json
import os
import random

from . import t1_path
from .gen import build_record

# 大网格桶:与 ood_len3 的网格范围(17-24)对齐
BIG_BUCKETS = {
    "T1-corridor-01": {"grid": [17, 22], "goal_man": [12, 30],
                       "detour": [2, 16], "n_obs": [20, 40], "kmax": 7},
    "T1-rooms-01": {"grid": [16, 22], "goal_man": [12, 30],
                    "detour": [2, 14], "n_obs": [14, 26], "kmax": 5},
    "T1-gate-01": {"grid": [18, 24], "path_len": [30, 50], "n_obs": [2, 8]},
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
        print(f"[genlong] dedup {d}: +{len(used) - n0}", flush=True)
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--lo", type=int, default=30, help="path_len 下界")
    ap.add_argument("--hi", type=int, default=50, help="path_len 上界")
    ap.add_argument("--big-short", action="store_true",
                    help="大网格+短路径(lo/hi 用 5/15),用于拆开网格与长度")
    ap.add_argument("--dedup", default="data/pilot_v8,data/ood_len2,data/ood_len3")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--split", default="train",
                    help="split_role 标签(生成评测集时用 ood_len4)")
    ap.add_argument("--detour-min", type=int, default=0,
                    help=">0 时只保留 detour>=该值的题(高绕行训练集)")
    ap.add_argument("--n-obs-max", type=int, default=0,
                    help=">0 时只保留 n_obstacles<=该值的题(对齐障碍密度)")
    ap.add_argument("--grid-max", type=int, default=0,
                    help=">0 时只保留 h<=该值的题(对齐网格尺寸)")
    ap.add_argument("--id-prefix", default="T1-LT",
                    help="sample_id 前缀,便于区分训练集与评测集")
    args = ap.parse_args()

    buckets = {k: dict(v) for k, v in BIG_BUCKETS.items()}
    if args.hi >= 51:
        # 51-65 步需要更大网格:原 16-24 网格的曼哈顿上界约 46,物理上到不了。
        # 换成 24-30 网格(与 ood_len4 外推目标一致)。
        buckets.update({
            "T1-corridor-01": {"grid": [24, 30], "goal_man": [20, 40],
                               "detour": [2, 20], "n_obs": [30, 60], "kmax": 9},
            "T1-rooms-01": {"grid": [22, 30], "goal_man": [20, 40],
                            "detour": [2, 18], "n_obs": [20, 40], "kmax": 6},
            "T1-gate-01": {"grid": [26, 32], "path_len": [51, 65], "n_obs": [2, 10]},
        })
        print("[genlong] 大网格模式(hi>=51):24-32", flush=True)

    if args.detour_min > 0:
        # 高绕行模式(2026-12-04):rooms 在 16-22 网格上 detour>=8 且 36-50 步
        # 只有 1.6% 命中率,几乎造不出来。换 20-26 网格 -> 46%。
        buckets.update({
            "T1-rooms-01": {"grid": [20, 26], "goal_man": [20, 45],
                            "detour": [6, 20], "n_obs": [20, 45], "kmax": 6},
            "T1-corridor-01": {"grid": [20, 26], "goal_man": [20, 45],
                               "detour": [6, 20], "n_obs": [24, 55], "kmax": 7},
        })
        # 只造 rooms/corridor(高绕行的两个模板;gate 的 detour 本来就小)
        tids = ["T1-rooms-01", "T1-corridor-01"]
        print("[genlong] 高绕行模式:20-26 网格, rooms+corridor", flush=True)
    else:
        tids = list(buckets)

    if args.big_short:
        # 大网格(16-24)上曼哈顿距离本身就 ≥12,设 5 会让生成器空转。
        # 实测大网格 corridor 的 topt 分布:{10:117, 20:154, 30:29}(n=300),
        # 所以 10-18 是"大网格能给出的最短路径"区间。
        args.lo, args.hi = 10, 18

    rng = random.Random(args.seed)
    used = _dedup_keys([x for x in args.dedup.split(",") if x])

    recs = []
    tries = 0
    while len(recs) < args.n and tries < 600000:
        tries += 1
        tid = tids[len(recs) % len(tids)]
        try:
            out = t1_path.gen(tid, rng, buckets[tid])
        except Exception:
            continue
        L = out["complexity"]["path_len"]
        if L is None or not (args.lo <= L <= args.hi):
            continue
        if args.detour_min > 0:
            det = out["complexity"].get("detour")
            if det is None or det < args.detour_min:
                continue
        if args.n_obs_max > 0:
            nob = out["complexity"].get("n_obstacles") or 0
            if nob > args.n_obs_max:
                continue
        if args.grid_max > 0:
            if out["params"]["h"] > args.grid_max or out["params"]["w"] > args.grid_max:
                continue
        h = t1_path.to_structure(tid, out["params"],
                                 out["complexity"]).param_hash()
        if ("T1", h) in used:
            continue
        used.add(("T1", h))
        tag = "bigshort" if args.big_short else "long"
        rec = build_record("T1", tid, out, len(recs), "plain", args.split, rng,
                           meta_extra={"longtrain": tag,
                                       "len_range": [args.lo, args.hi]})
        sid = f"{args.id_prefix}-{len(recs):05d}"
        rec["sample_id"] = sid
        rec["pair_group"] = sid
        recs.append(rec)
        if len(recs) % 200 == 0:
            print(f"[genlong] {len(recs)}/{args.n} (tries={tries})", flush=True)

    if len(recs) < args.n:
        print(f"[genlong] **只造出 {len(recs)}/{args.n}**(tries={tries}),"
              f"可能约束太紧", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[genlong] wrote {len(recs)} -> {args.out}", flush=True)
    if recs:
        lens = sorted(r["complexity"]["path_len"] for r in recs)
        hs = sorted(r["params"]["h"] for r in recs)
        print(f"[genlong] path_len min={lens[0]} med={lens[len(lens)//2]} "
              f"max={lens[-1]}", flush=True)
        print(f"[genlong] grid_h  min={hs[0]} med={hs[len(hs)//2]} max={hs[-1]}",
              flush=True)


if __name__ == "__main__":
    main()
