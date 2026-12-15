# -*- coding: utf-8 -*-
"""T2L 数据:新增长路径 T1 训练集(16–30)+ 冻结 ood_len2(31–40)。

- 训练集只用于 DAgger/蒸馏,**绝不包含 ood_len 原题**;
- ood_len2 在训练前生成并冻结,仅用于外推评测;
- 三模板(corridor/rooms/gate)各自按长度过滤。

用法(VPS):
  python -m harpll.gen_t2_long --out-train data/t2long \
      --out-ood2 data/ood_len2
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from . import registry, t1_path
from .gen import build_record

TRAIN_SPEC = {
    "T1-corridor-01": (250, [dict(registry.BUCKETS["T1-corridor-01"]["len_ood"][0]),
                             dict(registry.BUCKETS["T1-corridor-01"]["len_ood"][1])]),
    "T1-rooms-01": (250, [dict(registry.BUCKETS["T1-rooms-01"]["len_ood"][0]),
                          dict(registry.BUCKETS["T1-rooms-01"]["len_ood"][1])]),
    "T1-gate-01": (100, [dict(registry.BUCKETS["T1-gate-01"]["len_ood"][0]),
                         {"grid": [9, 11], "path_len": [23, 30], "n_obs": [1, 6]}]),
}
OOD2_SPEC = {
    "T1-corridor-01": (17, [{"grid": [15, 17], "goal_man": [28, 32],
                             "detour": [2, 10], "n_obs": [12, 24]}]),
    "T1-rooms-01": (17, [{"grid": [15, 17], "goal_man": [28, 32],
                          "detour": [2, 10], "n_obs": [8, 18]}]),
    "T1-gate-01": (16, [{"grid": [12, 14], "path_len": [31, 40],
                         "n_obs": [2, 8]}]),
}


def gen_split(spec, lo, hi, used, rng, prefix, split):
    recs = []
    for tid, (target, buckets) in spec.items():
        made, tries = 0, 0
        while made < target and tries < 4000:
            tries += 1
            b = buckets[tries % len(buckets)]
            try:
                out = t1_path.gen(tid, rng, b)
            except Exception:
                continue
            L = out["complexity"]["path_len"]
            if L is None or not (lo <= L <= hi):
                continue
            h = t1_path.to_structure(tid, out["params"],
                                     out["complexity"]).param_hash()
            if ("T1", h) in used:
                continue
            used.add(("T1", h))
            rec = build_record("T1", tid, out, len(recs), "plain", split,
                               rng, meta_extra={"t2long": f"{lo}-{hi}"})
            sid = f"{prefix}-{len(recs):05d}"
            rec["sample_id"] = sid
            rec["pair_group"] = sid
            recs.append(rec)
            made += 1
        print(f"  {tid}: {made}/{target} (tries={tries})", flush=True)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/pilot_v8")
    ap.add_argument("--out-train", default="data/t2long")
    ap.add_argument("--out-ood2", default="data/ood_len2")
    ap.add_argument("--seed", type=int, default=20261125)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    base = [json.loads(l) for l in
            open(os.path.join(args.base, "samples.jsonl"), encoding="utf-8")]
    used = {(r["family"], r["struct_id"]["param_hash"]) for r in base
            if r["family"] == "T1"}
    print(f"[t2long] base T1 hashes={len(used)}", flush=True)

    print("[t2long] train 16–30:", flush=True)
    train = gen_split(TRAIN_SPEC, 16, 30, used, rng, "T1-LT", "train")
    print("[t2long] ood_len2 31–40:", flush=True)
    ood2 = gen_split(OOD2_SPEC, 31, 40, used, rng, "T1-L2", "ood_len2")

    for d, recs in ((args.out_train, train), (args.out_ood2, ood2)):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "samples.jsonl"), "w",
                  encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        hist = dict(sorted(Counter(
            len(r["answer"]["actions"]) for r in recs).items()))
        json.dump({"n": len(recs), "length_hist": hist,
                   "seed": args.seed, "source": args.base},
                  open(os.path.join(d, "manifest.json"), "w",
                       encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[t2long] {d}: n={len(recs)} hist={hist}", flush=True)


if __name__ == "__main__":
    main()
