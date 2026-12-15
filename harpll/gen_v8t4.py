# -*- coding: utf-8 -*-
"""v8+T4 增补配比臂(pilot_v8t4):在 v8(=v5+666 长路径)之上,给 4 个 T4 train
模板增补"中长 trace"桶(stmts 10-13,高于 v5 train 上限 10、低于 len_ood 下界 14),
目标 = 修 A 线的 T4/comp 回退(T4 7/60 vs 22/60 p=0.0025),同时保留 v8 的长度增益。

设计要点(对应 docs/PREREG-detour-planner.md 的后续项与 AB-第三梯队报告 §7.1):
  - 唯一变量 = T4 train 中长 trace 配额;v8 全部行逐字保留;
  - 增补量 --per-t4(默认 60/模板,4 模板 +240 行):T1 占比从 v8 的 ~47% 稀释回 ~40%,
    预期缓解 T4 挤出;不追求完全复原 v5 的 T4 水平;
  - 冻结纪律:测试 split 逐字不动;新记录 param_hash 与全部已有记录零交集;
    splits.assign 非 train band 一律拒收;
  - stage 边界由 manifest 重算(T4 上限上移是本臂的实验变量之一,如实记录)。

用法: python -m harpll.gen_v8t4 --base out/pilot_v8 --out out/pilot_v8t4 --per-t4 60
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter

from . import audits, registry, splits
from . import t4_program
from .gen import build_record

T4_TPLS = ("T4-seq-01", "T4-branch-01", "T4-loop-01")  # branchloop 注册即 ood_comp,不进 train
_MID_BUCKET = {"stmts": [10, 13], "k": [1, 3]}  # v8 train 上限=10, len_ood 下界=14


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="out/pilot_v8")
    ap.add_argument("--out", default="out/pilot_v8t4")
    ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--per-t4", type=int, default=60,
                    help="每个 T4 train 模板的中长 trace 增补数")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    base = [json.loads(l) for l in
            open(os.path.join(args.base, "samples.jsonl"), encoding="utf-8")]
    base_md5 = hashlib.md5(open(os.path.join(args.base, "samples.jsonl"),
                                "rb").read()).hexdigest()
    frozen = [r for r in base if r["split_role"] != "train"]
    base_train = [r for r in base if r["split_role"] == "train"]
    used = {(r["family"], r["struct_id"]["param_hash"]) for r in base}
    print(f"[base] {args.base} md5={base_md5} train={len(base_train)} "
          f"frozen={len(frozen)}")

    new_recs, dup_drop, band_drop = [], 0, 0
    idx = len(base_train)
    for tid in T4_TPLS:
        b = dict(registry.bucket(tid, "train"))
        # 中长 trace 桶:上限不超过该模板 train 上限 +3,且严格低于 len_ood 下界 14
        hi = min(_MID_BUCKET["stmts"][1], b["stmts"][1] + 3)
        b["stmts"] = [max(b["stmts"][0], _MID_BUCKET["stmts"][0]), hi]
        b["k"] = list(_MID_BUCKET["k"])
        made, tries, max_tries = 0, 0, 80 * args.per_t4
        while made < args.per_t4 and tries < max_tries:
            tries += 1
            try:
                out = t4_program.gen(tid, rng, b)
            except RuntimeError:
                continue
            st = t4_program.to_structure(tid, out["params"], out["complexity"])
            h = st.param_hash()
            if ("T4", h) in used:
                dup_drop += 1
                continue
            style = rng.choice(registry.TRAIN_STYLES)
            band = splits.assign(st, style=style, is_len_ood=False)
            if band != "train":
                band_drop += 1
                continue
            rec = build_record("T4", tid, out, idx, style, "train", rng)
            idx += 1
            rec["sample_id"] = f"T4-V8T4-{len(new_recs):05d}"
            rec["pair_group"] = rec["sample_id"]
            rec["meta"]["v5_bucket"] = "t4mid"
            rec["meta"]["stage_source"] = None
            new_recs.append(rec)
            used.add(("T4", h))
            made += 1
        print(f"  {tid}: +{made}/{args.per_t4} (tries={tries})", flush=True)

    all_rows = base + new_recs
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md5 = hashlib.md5(open(os.path.join(args.out, "samples.jsonl"),
                           "rb").read()).hexdigest()

    # ---- manifest:继承 base 的冻结元数据,重算 stage 边界 ----
    from .gen_v5 import stage_boundaries, gold_len
    bounds = stage_boundaries(base_train + new_recs)
    man = {"base": args.base, "base_md5": base_md5,
           "new": "v8 + T4 mid-trace boost (per-t4=%d, seed=%d)"
                  % (args.per_t4, args.seed),
           "md5": md5, "stage_boundaries": bounds}
    with open(os.path.join(args.out, "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)

    # ---- 审计(A0-A7, 全量: base + 新 T4) ----
    records = new_recs + base
    bases_by_id = {r["sample_id"]: r["params"] for r in records}
    report, ok = audits.run(records, bases_by_id=bases_by_id)
    print("AUDIT:", "PASS" if ok else "FAIL", flush=True)
    for k, v in report.items():
        print(f"  {k}: {'pass' if v['pass'] else 'FAIL'}", flush=True)
    if not ok:
        raise SystemExit(1)
    cnt = Counter(r["split_role"] for r in all_rows)
    fam = Counter(r["family"] for r in base_train + new_recs)
    print(f"[done] {args.out} md5={md5} rows={len(all_rows)} "
          f"train={cnt['train']} train_fam={dict(fam)}", flush=True)


if __name__ == "__main__":
    main()
