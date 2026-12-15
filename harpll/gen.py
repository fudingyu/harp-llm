"""数据生成 CLI。

用法（项目根目录）:
  python -m harpll.gen --out out/pilot_v0

产出: <out>/samples.jsonl + manifest.json + audit_report.json
审计任一硬项失败 → exit 1。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter

from . import audits, counterfactual, crossdomain, registry, splits
from . import t1_path, t2_transfer, t4_program
from .structure import Structure

_FAM = {
    "T1": {"mod": t1_path, "struct": t1_path.to_structure},
    "T2": {"mod": t2_transfer, "struct": t2_transfer.to_structure},
    "T4": {"mod": t4_program, "struct": t4_program.to_structure},
}


def _cjk_tokens(text: str) -> float:
    """CJK 字符 ≈1 token/字, ASCII ≈1 token/4 字符（chars/4 对中文低估 30-45%）。"""
    cjk = sum(1 for ch in text if ord(ch) > 0x2E7F)
    return cjk + (len(text) - cjk) / 4


def build_record(fam: str, tpl_id: str, out: dict, idx: int, style: str,
                 split: str, rng: random.Random, meta_extra: dict | None = None) -> dict:
    mod = _FAM[fam]["mod"]
    struct: Structure = _FAM[fam]["struct"](tpl_id, out["params"], out["complexity"])
    sample_id = f"{fam}-{idx:05d}"
    views = mod.render_views(struct, style)
    tk = sum(_cjk_tokens(v) for v in views.values())
    rec = {
        "sample_id": sample_id,
        "struct_id": {"family": fam, "template_id": tpl_id,
                      "param_hash": struct.param_hash()},
        "complexity": out["complexity"],
        "split_role": split,
        "views": views,
        "answer": out["answer"],
        "trajectory": out["trajectory"],
        "z_labels": out["z"],
        "pair_group": sample_id,
        "family": fam,
        "template_id": tpl_id,
        "params": out["params"],
        "style": style,
        "meta": {
            "generator_version": f"harpll-{__import__('harpll').__version__}",
            "registry_version": registry.REGISTRY_VERSION,
            "normalization": "v1",
            # C2 记账字段: CJK 感知估算; tokenizer 定型后替换为实测
            "token_est": {"approx_tokens": round(tk),
                          "method": "cjk_aware_v1"},
            **(meta_extra or {}),
        },
    }
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/pilot_v0")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--per-template", type=int, default=60,
                    help="每个 train 模板生成的训练桶样本数")
    ap.add_argument("--comp-n", type=int, default=20, help="每个 ood_comp 模板样本数")
    ap.add_argument("--len-ood-n", type=int, default=10, help="每个长度 OOD 桶样本数")
    ap.add_argument("--style-n", type=int, default=12, help="每模板 held-out 风格样本数")
    ap.add_argument("--cf-n", type=int, default=8, help="每族反事实对数")
    ap.add_argument("--cross-n", type=int, default=6, help="跨域影子样本数")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    records: list = []
    idx = 0
    bases: dict = {}          # sample_id -> params（A6 用）
    iid_test_by_fam: dict = {}
    train_records_by_tpl: dict = {}

    # 1) train 模板: 训练桶 + 长度 OOD 桶 + held-out 风格
    for fam in ("T1", "T2", "T4"):
        mod = _FAM[fam]["mod"]
        for tpl in registry.family_templates(fam, "train"):
            tpl_id = tpl["id"]
            bucket = registry.bucket(tpl_id, "train")
            # 训练集去重: 同模板同参数只留一份（重复=同题双份, 浪费预算+加倍权重）
            seen_hash: set = set()
            made = 0
            tries = 0
            while made < args.per_template and tries < args.per_template * 10:
                tries += 1
                out = mod.gen(tpl_id, rng, bucket)
                out["_family"] = fam
                struct = _FAM[fam]["struct"](tpl_id, out["params"], out["complexity"])
                h = struct.param_hash()
                if h in seen_hash:
                    continue
                seen_hash.add(h)
                style = rng.choice(registry.TRAIN_STYLES)
                split = splits.assign(struct, style=style, is_len_ood=False)
                records.append(build_record(fam, tpl_id, out, idx, style, split, rng))
                sid = records[-1]["sample_id"]
                bases[sid] = out["params"]
                if split == "iid_test":
                    iid_test_by_fam.setdefault(fam, []).append(records[-1])
                if split == "train":
                    train_records_by_tpl.setdefault(tpl_id, []).append(records[-1])
                made += 1
                idx += 1
            for bi, lb in enumerate(registry.bucket(tpl_id, "len_ood")):
                for _ in range(args.len_ood_n):
                    out = mod.gen(tpl_id, rng, lb)
                    out["_family"] = fam
                    struct = _FAM[fam]["struct"](tpl_id, out["params"], out["complexity"])
                    split = splits.assign(struct, style="plain", is_len_ood=True,
                                          len_bucket=bi)
                    records.append(build_record(
                        fam, tpl_id, out, idx, "plain", split, rng,
                        {"len_bucket": bi}))
                    bases[records[-1]["sample_id"]] = out["params"]
                    idx += 1
            # 表达 OOD = 同结构孪生换 held-out 风格（规范 §5.2: 同 param_hash,
            # 仅表层风格不同）; 同一 (孪生, 风格) 不重复采样
            for style in registry.HELDOUT_STYLES:
                twins = train_records_by_tpl.get(tpl_id, [])
                if not twins:
                    continue
                pool = twins[:]
                rng.shuffle(pool)
                picked: list = []
                used: set = set()
                for tw in pool:
                    if tw["sample_id"] in used:
                        continue
                    used.add(tw["sample_id"])
                    picked.append(tw)
                    if len(picked) >= args.style_n:
                        break
                for twin in picked:
                    out = {"params": twin["params"], "answer": twin["answer"],
                           "trajectory": twin["trajectory"],
                           "z": twin["z_labels"],
                           "complexity": twin["complexity"]}
                    records.append(build_record(
                        fam, tpl_id, out, idx, style, "ood_style", rng,
                        {"style_of": twin["sample_id"]}))
                    bases[records[-1]["sample_id"]] = twin["params"]
                    idx += 1

    # 2) ood_comp 模板（难度对齐: 按 train 同 ood_axis 复杂度直方图选样,
    #    隔离"组合新颖"这一个变量, 不让难度漂移混入归因）
    for fam in ("T1", "T2", "T4"):
        mod = _FAM[fam]["mod"]
        for tpl in registry.family_templates(fam, "ood_comp"):
            tpl_id = tpl["id"]
            axis = tpl["ood_axis"]
            bucket = registry.bucket(tpl_id, "train")
            train_vals = []
            for t2 in registry.family_templates(fam, "train"):
                if t2["ood_axis"] != axis:
                    continue
                train_vals += [r["complexity"][axis]
                               for r in train_records_by_tpl.get(t2["id"], [])
                               if r["complexity"].get(axis) is not None]
            if train_vals:
                cnt = Counter(train_vals)
                total = sum(cnt.values())
                raw = {v: c * args.comp_n / total for v, c in cnt.items()}
                targets = {v: int(x) for v, x in raw.items()}
                rem = args.comp_n - sum(targets.values())
                for v in sorted(raw, key=lambda v: raw[v] - int(raw[v]),
                                reverse=True):
                    if rem <= 0:
                        break
                    targets[v] += 1
                    rem -= 1
            else:
                targets = {}
            # 候选池（4×）+ 逐桶取样
            cands = []
            tries = 0
            need = max(args.comp_n * 4, 12)
            while len(cands) < need and tries < need * 6:
                tries += 1
                try:
                    out = mod.gen(tpl_id, rng, bucket)
                except RuntimeError:
                    continue
                out["_family"] = fam
                cands.append(out)
            by_bin: dict = {}
            for out in cands:
                v = out["complexity"].get(axis)
                if v is not None:
                    by_bin.setdefault(v, []).append(out)
            used_hash: set = set()
            for v in sorted(targets):
                for out in by_bin.get(v, [])[:targets[v]]:
                    st = _FAM[fam]["struct"](tpl_id, out["params"],
                                             out["complexity"])
                    h = st.param_hash()
                    if h in used_hash:
                        continue
                    used_hash.add(h)
                    records.append(build_record(fam, tpl_id, out, idx, "plain",
                                                "ood_comp", rng))
                    bases[records[-1]["sample_id"]] = out["params"]
                    idx += 1

    # 3) 反事实对（基样本取自 iid_test）
    cf_bases = {}
    for fam in ("T1", "T2", "T4"):
        pool = [r for r in iid_test_by_fam.get(fam, [])
                if not r["answer"].get("unreachable")]
        rng.shuffle(pool)
        made = 0
        for base_rec in pool:
            if made >= args.cf_n:
                break
            base = {"params": base_rec["params"], "answer": base_rec["answer"],
                    "_family": fam}
            out = counterfactual.make_counterfactual(base, rng)
            if out is None:
                continue
            tpl_id = base_rec["template_id"]
            records.append(build_record(
                fam, tpl_id, out, idx, "plain", "counterfactual", rng,
                {"cf_of": base_rec["sample_id"], "cf_flip": out["meta_cf"]["flip"]}))
            bases[records[-1]["sample_id"]] = out["params"]
            cf_bases[records[-1]["sample_id"]] = base_rec["sample_id"]
            made += 1
            idx += 1

    # 4) 跨域影子（T1 走廊 → T2 链）
    corridor_pool = [r for r in records
                     if r["template_id"] == "T1-corridor-01"
                     and r["split_role"] == "train"
                     and r["trajectory"] is not None]
    rng.shuffle(corridor_pool)
    made = 0
    for src in corridor_pool:
        if made >= args.cross_n:
            break
        src_out = {"params": src["params"], "answer": src["answer"],
                   "trajectory": src["trajectory"]}
        out = crossdomain.t1_to_t2_shadow(src_out, src["sample_id"], rng)
        if out is None:
            continue
        records.append(build_record("T2", "T2-chain-01", out, idx, "plain",
                                    "ood_domain", rng, out["meta_cross"]))
        bases[records[-1]["sample_id"]] = out["params"]
        made += 1
        idx += 1

    # 5) 审计门禁
    report, ok = audits.run(records, bases_by_id=bases)

    # 6) 落盘
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts: dict = {}
    for r in records:
        counts[f"{r['family']}/{r['split_role']}"] = \
            counts.get(f"{r['family']}/{r['split_role']}", 0) + 1
    manifest = {
        "seed": args.seed, "n_samples": len(records), "counts": counts,
        "registry_version": registry.REGISTRY_VERSION,
        "c1_mismatch_recipe": ("C1 为训练期配对策略: 将样本 i 的锚视角与 "
                              "pair_group 不同的样本 (i + N//7) mod N 的视角配对; "
                              "无需额外数据"),
        "c2_accounting": "token_est 为 CJK 感知估算(cjk_aware_v1); tokenizer 定型后替换为实测并记录 FLOPs",
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("AUDIT:", "PASS" if ok else "FAIL")
    for k, v in report.items():
        print(f"  {k}: {'pass' if v['pass'] else 'FAIL'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
