# -*- coding: utf-8 -*-
"""v8 剂量加倍臂(pilot_v8):v5 的 2502 行逐字保留 + T1 长路径桶加倍增补(222/模板)。

设计(PREREG-v5 §8 2026-11-19 条):
  - 唯一变量 = T1 corridor/rooms/gate 的长路径训练样本(path 13-15 / gate 11-14);
    v5 全部 train 行与冻结 split 逐字节不动(T2/T4 对照臂零采样噪声)。
  - 冻结 ood_len 的 T1 50 题全部严格更长(corridor/rooms ≥16, gate ≥15)
    → 训练上限提高到 15/14 不破坏轴分离。
  - 加性而非替换:总行数 2502 → 2835(+13.3%),12ep 步数同步 +13%;
    v7(+111)证明剂量阳性(ood_len 37/150),v8 测剂量响应(+222)。
    T1 族占比 33%→47%;comp/T4 代价预期随剂量放大,与协议叠乘读数分开记账。

用法: python -m harpll.gen_v8 --base data/pilot_v5 --out data/pilot_v8 --per-template 222
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter

from . import audits, registry, splits
from . import t1_path
from .gen import build_record

T1_TRAIN_TPLS = ("T1-corridor-01", "T1-rooms-01", "T1-gate-01")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="out/pilot_v5")
    ap.add_argument("--out", default="data/pilot_v8")
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--per-template", type=int, default=222,
                    help="每个 T1 train 模板的长路径增补数(9 模板均衡下 40%)")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    base = [json.loads(l) for l in
            open(os.path.join(args.base, "samples.jsonl"), encoding="utf-8")]
    base_md5 = hashlib.md5(open(os.path.join(args.base, "samples.jsonl"),
                                "rb").read()).hexdigest()
    used = {(r["family"], r["struct_id"]["param_hash"]) for r in base}
    print(f"[base] {args.base} md5={base_md5} n={len(base)}")

    new_recs, dup, band_drop = [], 0, 0
    for tid in T1_TRAIN_TPLS:
        b = dict(registry.bucket(tid, "train_long_t1"))
        made, tries, max_tries = 0, 0, 80 * args.per_template
        while made < args.per_template and tries < max_tries:
            tries += 1
            try:
                out = t1_path.gen(tid, rng, b)
            except RuntimeError:
                continue
            st = t1_path.to_structure(tid, out["params"], out["complexity"])
            h = st.param_hash()
            if ("T1", h) in used:
                dup += 1
                continue
            style = "plain"
            if splits.assign(st, style=style, is_len_ood=False) != "train":
                band_drop += 1
                continue
            rec = build_record("T1", tid, out, len(new_recs), style, "train",
                               rng, meta_extra={"v8_bucket": "t1long2x"})
            sid = f"T1-V8-{len(new_recs):05d}"
            rec["sample_id"] = sid
            rec["pair_group"] = sid
            new_recs.append(rec)
            used.add(("T1", h))
            made += 1
        print(f"  {tid}: +{made} (tries={tries}, dup={dup}, band_drop={band_drop})",
              flush=True)
        if made < args.per_template:
            print(f"[FAIL] {tid} 只生成 {made}/{args.per_template}")
            sys.exit(2)

    records = base + new_recs  # 顺序: v5 原序在前, 增补在后
    train = [r for r in records if r["split_role"] == "train"]
    t1 = [r for r in train if r["family"] == "T1"]
    print(f"[train] {len(base) - 491} + {len(new_recs)} = {len(train)}")
    print("[T1 path hist]", dict(sorted(Counter(
        len(r["answer"]["actions"]) for r in t1).items())))

    # ---- 审计(A0-A7, 全量) ----
    bases_by_id = {r["sample_id"]: r["params"] for r in records}
    report, ok = audits.run(records, bases_by_id=bases_by_id)
    print("AUDIT:", "PASS" if ok else "FAIL")
    for k, v in report.items():
        print(f"  {k}: {'pass' if v['pass'] else 'FAIL'}")
    if not ok:
        sys.exit(1)

    # ---- 落盘 ----
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_md5 = hashlib.md5(open(os.path.join(args.out, "samples.jsonl"),
                               "rb").read()).hexdigest()
    counts = Counter(f"{r['family']}/{r['split_role']}" for r in records)
    base_manifest = json.load(open(os.path.join(args.base, "manifest.json"),
                                   encoding="utf-8"))
    phi_t1 = sum(len(r["answer"]["actions"]) >= 8 for r in t1) / max(len(t1), 1)
    manifest = {
        "seed": args.seed, "n_samples": len(records), "counts": dict(counts),
        "registry_version": registry.REGISTRY_VERSION,
        "base_md5": base_md5, "base_dir": args.base,
        "samples_md5": out_md5,
        "v8_mix": {"long_t1_per_template": args.per_template,
                   "long_t1_total": len(new_recs),
                   "train_long_t1": registry.BUCKETS["T1-corridor-01"]["train_long_t1"]},
        "phi": {"t1_len_ge8": round(phi_t1, 4)},
        "stage_boundaries": __import__("harpll.gen_v5", fromlist=["x"]).stage_boundaries(train),
        "frozen_split_md5": base_manifest["frozen_split_md5"],
        "note": ("v8 加性剂量臂: v5 逐字保留 + T1 长路径加倍增补(path 13-15, gate 11-14, 222/模板);"
                 "冻结 ood_len T1 全部严格更长(corridor/rooms>=16, gate>=15);"
                 "T2/T4 对照臂与 v5 完全同分布同样本"),
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[done] {args.out} md5={out_md5}")


if __name__ == "__main__":
    main()
