# -*- coding: utf-8 -*-
"""v5 数据合成(pilot_v5):train 463→~2500,冻结 split 逐字保留,φ 旋钮+模板平衡。

设计依据 PREREGISTRATION-v5 §2:
  - 测试 split 原样复用:pilot_v2 全部非 train split 逐字节复制,新记录只进 train;
    splits.assign 按 param_hash 定带 → 新 train 记录与冻结 split 零 hash 交集(A3 结构性满足)
  - 深度分层原料:T1 补短计划(registry v0.2 train_short,path 5;2-4 段几何不可行,
    见 §8 变更记录)、T2 补长链(train_long n=5,ref_len≤6<ood_len 下界 7)
  - φ 旋钮:T1 len≥8 ≥40% 且 T2 ops≥4 ≥40%(不足则拒绝落盘)
  - episode 制度(保守版):各 train 模板数量均衡(补齐至 --target/模板)
  - 深度分层边界:按 gold 长度(T1 actions/T2 ops/T4 trace 语句数)逐族三等分,
    冻结写入 manifest.stage_boundaries

用法: python -m harpll.gen_v5 --base out/pilot_v2 --out out/pilot_v5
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
from . import t1_path, t2_transfer, t4_program
from .gen import build_record
from .structure import Structure

_FAM = {"T1": t1_path, "T2": t2_transfer, "T4": t4_program}
_STRUCT = {"T1": t1_path.to_structure, "T2": t2_transfer.to_structure,
           "T4": t4_program.to_structure}


def gold_len(rec: dict) -> int:
    """gold 序列长度(深度分层与 φ 的统一口径)。"""
    fam, a = rec["family"], rec["answer"]
    if fam == "T1":
        return len(a["actions"])
    if fam == "T2":
        return len(a["ops"])
    _, trace, _, _ = t4_program.interpret(rec["params"]["prog"])
    return len(trace)


def stage_boundaries(train_recs: list) -> dict:
    """逐族 gold 长度三等分边界(stage1/2/3);返回 {fam: [b12, b23]}:
    len ≤ b12 → stage1;(b12, b23] → stage2;> b23 → stage3(边界值归下一段)。"""
    out = {}
    for fam in ("T1", "T2", "T4"):
        lens = sorted(gold_len(r) for r in train_recs if r["family"] == fam)
        n = len(lens)
        b12, b23 = lens[n // 3 - 1], lens[2 * n // 3 - 1]
        out[fam] = {"b12": b12, "b23": b23,
                    "stage1": [lens[0], b12], "stage2": [b12, b23],
                    "stage3": [b23, lens[-1]],
                    "n": {s: sum(1 for x in lens if
                                 (s == 1 and x <= b12) or
                                 (s == 2 and b12 < x <= b23) or
                                 (s == 3 and x > b23))
                          for s in (1, 2, 3)}}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="out/pilot_v2",
                    help="冻结基底数据目录(v2,提供全部测试 split + 原 train)")
    ap.add_argument("--out", default="out/pilot_v5")
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--target", type=int, default=278,
                    help="每个 train 模板的均衡目标数(9 模板 → ~2500)")
    ap.add_argument("--short-t1", type=int, default=56,
                    help="T1 corridor/rooms 每模板短计划(path 5)配额")
    ap.add_argument("--long-t2", type=int, default=138,
                    help="T2 每模板长链桶(n=5, φ 旋钮)配额")
    ap.add_argument("--long-t1", type=int, default=0,
                    help="v7: T1 corridor/rooms/gate 每模板长路径桶配额"
                         "(path 13-15 / gate 11-14,严格低于 len_ood 下界)")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    base = [json.loads(l) for l in
            open(os.path.join(args.base, "samples.jsonl"), encoding="utf-8")]
    base_md5 = hashlib.md5(open(os.path.join(args.base, "samples.jsonl"),
                                "rb").read()).hexdigest()
    frozen = [r for r in base if r["split_role"] != "train"]
    base_train = [r for r in base if r["split_role"] == "train"]
    used_hashes = {(r["family"], r["struct_id"]["param_hash"]) for r in base}
    print(f"[base] {args.base} md5={base_md5} train={len(base_train)} "
          f"frozen={len(frozen)}")

    # ---- 每模板补齐计划 ----
    base_cnt = Counter(r["template_id"] for r in base_train)
    need = {tpl["id"]: args.target - base_cnt.get(tpl["id"], 0)
            for tpl in registry.family_templates_role(None, "train")}
    print(f"[plan] 每模板补齐 → {need}")

    # ---- 生成新 train 记录 ----
    new_recs, band_drop, dup_drop = [], 0, 0
    seen_new = set()
    idx = 0
    for fam in ("T1", "T2", "T4"):
        mod = _FAM[fam]
        for tpl in registry.family_templates(fam, "train"):
            tid = tpl["id"]
            has_short = "train_short" in registry.BUCKETS.get(tid, {})
            has_long_t1 = "train_long_t1" in registry.BUCKETS.get(tid, {})
            quota = {"short": args.short_t1 if (fam == "T1" and has_short) else 0,
                     "t1long": args.long_t1 if (fam == "T1" and has_long_t1) else 0,
                     "long": args.long_t2 if fam == "T2" else 0}
            quota["plain"] = need[tid] - quota["short"] - quota["t1long"] - quota["long"]
            made = {"short": 0, "t1long": 0, "long": 0, "plain": 0}
            tries = 0
            max_tries = 60 * need[tid]
            while sum(made.values()) < need[tid] and tries < max_tries:
                tries += 1
                # 桶选择:未满配额的桶随机挑(带余量)
                open_q = [k for k in ("short", "t1long", "long", "plain")
                          if made[k] < quota[k]]
                if not open_q:
                    break
                # 优先补大配额桶,保证组成比例接近计划
                k = max(open_q, key=lambda x: quota[x] - made[x])
                if k == "short":
                    b = dict(registry.bucket(tid, "train_short"))
                elif k == "t1long":
                    b = dict(registry.bucket(tid, "train_long_t1"))
                elif k == "long":
                    b = dict(registry.bucket(tid, "train_long"))
                else:
                    b = dict(registry.bucket(tid, "train"))
                try:
                    out = mod.gen(tid, rng, b)
                except RuntimeError:
                    continue  # 生成失败换重试
                st: Structure = _STRUCT[fam](tid, out["params"], out["complexity"])
                h = st.param_hash()
                if (fam, h) in used_hashes or (fam, h) in seen_new:
                    dup_drop += 1
                    continue
                style = rng.choice(registry.TRAIN_STYLES)
                band = splits.assign(st, style=style, is_len_ood=False)
                if band != "train":
                    band_drop += 1  # 冻结纪律:非 train band 一律不进 v5
                    continue
                rec = build_record(fam, tid, out, idx, style, "train", rng)
                idx += 1
                sid = f"{fam}-V5-{len(new_recs):05d}"
                rec["sample_id"] = sid
                rec["pair_group"] = sid
                rec["meta"]["v5_bucket"] = k
                rec["meta"]["stage_source"] = None  # stage 由 manifest 边界计算
                new_recs.append(rec)
                seen_new.add((fam, h))
                made[k] += 1
            got = sum(made.values())
            if got < need[tid]:
                print(f"[warn] {tid} 只补到 {got}/{need[tid]} "
                      f"(tries={tries}, dup_drop={dup_drop}, band_drop={band_drop})",
                      flush=True)
            print(f"  {tid}: +{got} (short={made['short']} "
                  f"t1long={made['t1long']} long={made['long']} "
                  f"plain={made['plain']})", flush=True)

    train = base_train + new_recs
    print(f"[train] 原 {len(base_train)} + 新 {len(new_recs)} = {len(train)}")

    # ---- 验收:模板平衡 / φ / 深度分层 ----
    cnt = Counter(r["template_id"] for r in train)
    print(f"[balance] 各模板: {dict(sorted(cnt.items()))}")
    t1 = [r for r in train if r["family"] == "T1"]
    t2 = [r for r in train if r["family"] == "T2"]
    phi_t1 = sum(gold_len(r) >= 8 for r in t1) / max(len(t1), 1)
    phi_t2 = sum(gold_len(r) >= 4 for r in t2) / max(len(t2), 1)
    print(f"[phi] T1 len>=8: {phi_t1:.1%} (目标>=40%) | "
          f"T2 ops>=4: {phi_t2:.1%} (目标>=40%)")
    sb = stage_boundaries(train)
    for fam, d in sb.items():
        print(f"[stage] {fam}: b12={d['b12']} b23={d['b23']} "
              f"n={d['n']}")

    # ---- 审计(A0-A7, 全量: 冻结 split + 新 train) ----
    records = new_recs + base  # 冻结记录保持原序在前,新记录在后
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
    counts = Counter(f"{r['family']}/{r['split_role']}" for r in records)
    out_md5 = hashlib.md5(open(os.path.join(args.out, "samples.jsonl"),
                               "rb").read()).hexdigest()
    manifest = {
        "seed": args.seed, "n_samples": len(records),
        "counts": dict(counts),
        "registry_version": registry.REGISTRY_VERSION,
        "base_md5": base_md5, "base_dir": args.base,
        "samples_md5": out_md5,
        "target_per_template": args.target,
        "v5_mix": {"short_t1": args.short_t1, "long_t2": args.long_t2,
                   "long_t1": args.long_t1},
        "phi": {"t1_len_ge8": round(phi_t1, 4), "t2_ops_ge4": round(phi_t2, 4),
                "gate": 0.40},
        "stage_boundaries": sb,
        "train_dup_drop": dup_drop, "band_drop": band_drop,
        "frozen_split_md5": hashlib.md5(json.dumps(
            [[r["sample_id"], r["struct_id"]["param_hash"], r["split_role"],
              r["views"]["nl"]] for r in frozen],
            ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "note": ("v5: 冻结 split 逐字保留(7 个非 train role);新记录仅进 train;"
                 "T1 最短可行 path=5(2-4 段几何不可行);T2 train_long ref_len<=6"
                 "<ood_len 下界 7;episode 制度=模板均衡(保守版,采样端在 o1_cot)"),
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[done] {args.out} md5={out_md5}")
    # φ 硬门:不足则失败退出(落盘仅作诊断用)
    if phi_t1 < 0.40 or phi_t2 < 0.40:
        print("[FAIL] φ 未达标 — 调整 --short-t1/--long-t2 配比后重跑")
        sys.exit(2)


if __name__ == "__main__":
    main()
