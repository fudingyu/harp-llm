# -*- coding: utf-8 -*-
"""实验 4 对照集:同样 300 题、同样 path_len 13-15,但**不加绕行**。

为什么要这个对照(docs/EXP4-DETOUR-AUG-RESULTS-2026-12-03.md §5/§6):
  实验 4 的增广集 `data/pilot_v8d` 把 path_len 13-15 的占比从 40.4% 抬到 50.3%
  (新增 300 题全部落在长尾,5-12 一题没加)。
  ⇒ 长度分布被改变,实验 4 的退化**无法归因于绕行**。

  本脚本造 `data/pilot_v8c`:
    - 与 v8d **完全相同**的规模(300 题)与长度窗口(13-15);
    - 但用**原始 train_long_t1 桶**(detour [2,3]),单题绕行 <=1,与 v8 同分布。

  若 v8c 也让带内掉到 ~0.30 ⇒ 实验 4 的退化完全由长度混杂解释;
  若 v8c 保持 ~0.60 而 v8d 掉到 0.30 ⇒ 退化由"绕行增广"本身造成。

用法:
  python -m harpll.gen_ctrl --base data/pilot_v8 --out data/pilot_v8c \
      --per-template 150 --seed 20261203
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter

from . import registry, t1_path
from .gen import build_record


T1_TRAIN_TPLS = ("T1-corridor-01", "T1-rooms-01")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/pilot_v8")
    ap.add_argument("--out", default="data/pilot_v8c")
    ap.add_argument("--per-template", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    base = [json.loads(l) for l in
            open(os.path.join(args.base, "samples.jsonl"), encoding="utf-8")]
    base_md5 = hashlib.md5(open(os.path.join(args.base, "samples.jsonl"),
                                "rb").read()).hexdigest()
    used = {(r["family"], r["struct_id"]["param_hash"]) for r in base}
    print(f"[base] {args.base} md5={base_md5} n={len(base)}")

    new_recs = []
    for tid in T1_TRAIN_TPLS:
        # 关键:用**原始** train_long_t1 桶(detour [2,3]),不加深封锁
        b = dict(registry.bucket(tid, "train_long_t1"))
        made, tries, dup = 0, 0, 0
        while made < args.per_template and tries < 400 * args.per_template:
            tries += 1
            try:
                out = t1_path.gen(tid, rng, b)
            except Exception:
                continue
            st = t1_path.to_structure(tid, out["params"], out["complexity"])
            h = st.param_hash()
            if ("T1", h) in used:
                dup += 1
                continue
            rec = build_record("T1", tid, out, len(new_recs), "plain", "train",
                               rng, meta_extra={"v8_bucket": "ctrl_no_detour"})
            sid = f"T1-VC-{len(new_recs):05d}"
            rec["sample_id"] = sid
            rec["pair_group"] = sid
            new_recs.append(rec)
            used.add(("T1", h))
            made += 1
        print(f"  {tid}: +{made} (tries={tries}, dup={dup})", flush=True)
        if made < args.per_template:
            print(f"[FAIL] {tid} 只生成 {made}/{args.per_template}")
            sys.exit(2)

    records = base + new_recs
    train = [r for r in records if r["split_role"] == "train"]
    t1 = [r for r in train if r["family"] == "T1"]
    n_base_train = sum(1 for r in base if r["split_role"] == "train")
    print(f"[train] {n_base_train} + {len(new_recs)} = {len(train)}")
    print("[T1 path hist]", dict(sorted(Counter(
        len(r["answer"]["actions"]) for r in t1).items())))

    from . import audits
    bases_by_id = {r["sample_id"]: r["params"] for r in records}
    report, ok = audits.run(records, bases_by_id=bases_by_id)
    print("AUDIT:", "PASS" if ok else "FAIL")
    if not ok:
        for k, v in report.items():
            if not v["pass"]:
                print(f"  FAIL: {k}")
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_md5 = hashlib.md5(open(os.path.join(args.out, "samples.jsonl"),
                               "rb").read()).hexdigest()
    manifest = {
        "seed": args.seed, "n_samples": len(records),
        "counts": dict(Counter(f"{r['family']}/{r['split_role']}"
                               for r in records)),
        "base_md5": base_md5, "base_dir": args.base, "samples_md5": out_md5,
        "purpose": ("实验 4 的对照:同样 300 题、同样 path_len 13-15,"
                    "但不加绕行(原始 train_long_t1 桶)。用于隔离长度混杂。"),
        "note": "与 data/pilot_v8d 唯一的差异 = 绕行步数",
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[done] {args.out} md5={out_md5}")


if __name__ == "__main__":
    main()
