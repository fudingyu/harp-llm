# -*- coding: utf-8 -*-
"""F3 数据:31–40 步训练集(GRPO 中段覆盖用)。

- 绝不包含 ood_len / ood_len2 / ood_len3 任何评测题(param_hash dedup);
- 训练 31–40 会把 ood_len2 变为带内:外推判读移至 ood_len3(已冻结,
  PREREG §13.3 纪律);本数据生成时即记录该口径变更。

用法(VPS):
  python -m harpll.gen_t2long2 --base data/pilot_v8 \
      --extra data/t2long,data/ood_len2,data/ood_len3 --out data/t2long2
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from . import t1_path
from .gen import build_record

TRAIN_SPEC = {
    "T1-corridor-01": (250, [{"grid": [15, 17], "goal_man": [28, 32],
                              "detour": [2, 10], "n_obs": [12, 24]}]),
    "T1-rooms-01": (250, [{"grid": [15, 17], "goal_man": [28, 32],
                           "detour": [2, 10], "n_obs": [8, 18]}]),
    "T1-gate-01": (100, [{"grid": [12, 14], "path_len": [31, 40],
                          "n_obs": [2, 8]}]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/pilot_v8")
    ap.add_argument("--extra", default="data/t2long,data/ood_len2,data/ood_len3")
    ap.add_argument("--out", default="data/t2long2")
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    used = set()
    for d in [args.base] + [x for x in args.extra.split(",") if x]:
        path = os.path.join(d, "samples.jsonl")
        if not os.path.exists(path):
            print(f"[m2] skip missing {path}", flush=True)
            continue
        n0 = len(used)
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["family"] == "T1":
                used.add(("T1", r["struct_id"]["param_hash"]))
        print(f"[m2] dedup {d}: +{len(used) - n0}", flush=True)

    recs = []
    for tid, (target, buckets) in TRAIN_SPEC.items():
        made, tries = 0, 0
        while made < target and tries < 200000:
            tries += 1
            b = buckets[tries % len(buckets)]
            try:
                out = t1_path.gen(tid, rng, b)
            except Exception:
                continue
            L = out["complexity"]["path_len"]
            if L is None or not (31 <= L <= 40):
                continue
            h = t1_path.to_structure(tid, out["params"],
                                     out["complexity"]).param_hash()
            if ("T1", h) in used:
                continue
            used.add(("T1", h))
            rec = build_record("T1", tid, out, len(recs), "plain",
                               "train", rng, meta_extra={"t2long": "31-40"})
            rec["sample_id"] = f"T1-M2-{len(recs):05d}"
            rec["pair_group"] = rec["sample_id"]
            recs.append(rec)
            made += 1
        print(f"  {tid}: {made}/{target} (tries={tries})", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hist = dict(sorted(Counter(len(r["answer"]["actions"])
                               for r in recs).items()))
    json.dump({"n": len(recs), "length_hist": hist, "seed": args.seed,
               "source": args.base, "dedup_extra": args.extra},
              open(os.path.join(args.out, "manifest.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[m2] {args.out}: n={len(recs)} hist={hist}", flush=True)


if __name__ == "__main__":
    main()
