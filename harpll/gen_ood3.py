# -*- coding: utf-8 -*-
"""B0:冻结 ood_len3(41–50)外推集(只生成,不训练)。

- 与 gen_t2_long 同构;dedup 对 pilot_v8 + 可选额外目录(t2long/ood_len2);
- 本轮(2026-11-28)仅冻结,不训练、不评测、不参与任何选择(PREREG §13.3)。

用法(VPS):
  python -m harpll.gen_ood3 --base data/pilot_v8 \
      --extra data/t2long,data/ood_len2 --out data/ood_len3
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from . import registry, t1_path
from .gen import build_record

OOD3_SPEC = {
    "T1-corridor-01": (17, [{"grid": [17, 20], "goal_man": [31, 34],
                             "detour": [2, 16], "n_obs": [20, 40],
                             "kmax": 7}]),
    "T1-rooms-01": (17, [{"grid": [16, 19], "goal_man": [30, 34],
                          "detour": [2, 14], "n_obs": [14, 26],
                          "kmax": 5}]),
    "T1-gate-01": (16, [{"grid": [22, 24], "path_len": [41, 50],
                         "n_obs": [2, 8]}]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/pilot_v8")
    ap.add_argument("--extra", default="",
                    help="额外 dedup 目录(逗号分隔,如 data/t2long,data/ood_len2)")
    ap.add_argument("--out", default="data/ood_len3")
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    used = set()
    for d in [args.base] + [x for x in args.extra.split(",") if x]:
        path = os.path.join(d, "samples.jsonl")
        if not os.path.exists(path):
            print(f"[ood3] skip missing {path}", flush=True)
            continue
        n0 = len(used)
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["family"] == "T1":
                used.add(("T1", r["struct_id"]["param_hash"]))
        print(f"[ood3] dedup {d}: +{len(used) - n0}", flush=True)

    recs = []
    for tid, (target, buckets) in OOD3_SPEC.items():
        made, tries = 0, 0
        while made < target and tries < 200000:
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
            rec = build_record("T1", tid, out, len(recs), "plain",
                               "ood_len3", rng,
                               meta_extra={"t2long": "41-50"})
            sid = f"T1-L3-{len(recs):05d}"
            rec["sample_id"] = sid
            rec["pair_group"] = sid
            recs.append(rec)
            made += 1
        print(f"  {tid}: {made}/{target} (tries={tries})", flush=True)

    # corridor 缺额 → rooms 补齐(组合偏移记 manifest)
    fill_tries = 0
    n_before_fill = len(recs)
    while len(recs) < 50 and fill_tries < 60000:
        fill_tries += 1
        try:
            out = t1_path.gen("T1-rooms-01", rng, OOD3_SPEC["T1-rooms-01"][1][0])
        except Exception:
            continue
        L = out["complexity"]["path_len"]
        if L is None or not (41 <= L <= 50):
            continue
        h_ = t1_path.to_structure("T1-rooms-01", out["params"],
                                  out["complexity"]).param_hash()
        if ("T1", h_) in used:
            continue
        used.add(("T1", h_))
        rec = build_record("T1", "T1-rooms-01", out, len(recs), "plain",
                           "ood_len3", rng, meta_extra={"t2long": "41-50"})
        rec["sample_id"] = f"T1-L3-{len(recs):05d}"
        rec["pair_group"] = rec["sample_id"]
        recs.append(rec)
    print(f"  fill(rooms): +{len(recs) - n_before_fill} "
          f"(tries={fill_tries})", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hist = dict(sorted(Counter(len(r["answer"]["actions"])
                               for r in recs).items()))
    json.dump({"n": len(recs), "length_hist": hist, "seed": args.seed,
               "source": args.base,
               "dedup_extra": args.extra},
              open(os.path.join(args.out, "manifest.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[ood3] {args.out}: n={len(recs)} hist={hist}", flush=True)


if __name__ == "__main__":
    main()
