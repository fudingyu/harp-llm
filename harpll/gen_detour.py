# -*- coding: utf-8 -*-
"""绕行步定向增广(2026-12-03)。

动机 —— 修正 docs/DEEP-BAND-DIAGNOSIS-2026-12-03.md §9.7 的错误前提:
  §9.7 说"落点邻障碍>=2 最缺、开阔区其次",据此做几何增广。普查后发现:
    train forced 步构成   open 58.0% / adjobs2 13.6% / corridor 26.3%
    ood_len3 forced 构成  open 72.2% / adjobs2  6.8% / corridor 20.3%
  **训练集的 adjobs2 占比反而比深带高**,几何构成几乎同分布 ⇒ 重新配比没有空间。

  用清洁口径(只看 gold 路径上、首次脱轨之前的步,避免脱轨后游荡步污染分母)
  重算 hazard,真正的热点是**局部绕行步**:

    正解会让曼哈顿距离 +1(必须先远离目标)的 forced 步
      n=36, hazard 25.00%
    正解让曼哈顿 -1 的 forced 步
      n=708, hazard 2.68%       Fisher 双尾 p = 1.9e-06

  控制 free 后仍显著(free<=3 内 18.75% vs 1.07%,p=1.1e-05),
  free==4 也独立显著(p=6.1e-06)⇒ 两个轴独立,绕行是主因。

  机制(9 个绕行脱轨点逐个人工核对):
    6/9 模型选了曼哈顿 -1 的"更靠近目标"方向, 2/9 选了 +1 的另一个方向。
    ⇒ **曼哈顿贪心偏置**:模型学会了"朝目标走",在必须绕路时选错。

  数据侧的缺口是可量化的:
    train      629/10924 = 5.76% 的 forced 步是绕行;每题 0.42 个
    ood_len3  111/1288  = 8.62%;每题 2.22 个
  即深带每题要连过 2.22 个绕行步,而训练里每题平均只有 0.42 个,
  且**单题最多只能出现 1 个**(train_long_t1 桶实测上限)。

本生成器:只提高"绕行步密度",不动长度轴(仍 path_len 13-15 < ood_len 下界 16)。

用法:
  python -m harpll.gen_detour --base data/pilot_v8 --out data/pilot_v8d \
      --per-template 300 --min-detour 2 --seed 20261203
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
from .geo import keep_actions
from .t1_value import T1Env
from .t1_path import canonical_path


def _man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def detour_profile(params):
    """gold 路径上的 (绕行 forced 步数, 总步数)。"""
    env = T1Env(params)
    acts, _ = canonical_path(params)
    if not acts:
        return None
    s = env.init_state()
    d = 0
    for a in acts:
        keep = keep_actions(env, s)
        if len(keep) == 1 and _man(env, env.step(s, keep[0])) > _man(env, s):
            d += 1
        s = env.step(s, a)
    return d, len(acts)


T1_TRAIN_TPLS = ("T1-corridor-01", "T1-rooms-01")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/pilot_v8")
    ap.add_argument("--out", default="data/pilot_v8d")
    ap.add_argument("--per-template", type=int, default=300)
    ap.add_argument("--min-detour", type=int, default=2,
                    help="只接受 gold 路径上绕行 forced 步 >= 该值的题")
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    base = [json.loads(l) for l in
            open(os.path.join(args.base, "samples.jsonl"), encoding="utf-8")]
    base_md5 = hashlib.md5(open(os.path.join(args.base, "samples.jsonl"),
                                "rb").read()).hexdigest()
    used = {(r["family"], r["struct_id"]["param_hash"]) for r in base}
    print(f"[base] {args.base} md5={base_md5} n={len(base)}")

    # 加性增广桶:长度窗口与 train_long_t1 相同(13-15),只放宽 detour 下界 + 加深封锁,
    # 这样"长度轴"完全不动 —— ood_len 的 T1 最短仍是 15(gate 模板),corridor/rooms 仍是 16。
    #
    # 桶参数是本地扫出来的(harpll/gen_detour.py 的 goal_man/detour/kmax 三元组):
    #   - goal_man 从 [11,14] 降到 [8,12]:目标更近,才留出"绕更多路"的长度预算;
    #   - detour [4,7] + kmax 6:单题可产出 2-3 个绕行步;
    #   - 关键副作用检查:path_len 仍分布在 13/14/15(不是全挤在 15)。
    # 实测(corridor/rooms 各 500 次):>=2 绕行步占 46-65%,len 13/14/15 均有。
    BUCKETS = {
        "T1-corridor-01": {"grid": [9, 11], "goal_man": [8, 12],
                           "detour": [4, 7], "path_len": [13, 15],
                           "n_obs": [4, 10], "kmax": 6},
        "T1-rooms-01": {"grid": [9, 11], "goal_man": [8, 12],
                        "detour": [4, 7], "path_len": [13, 15],
                        "n_obs": [3, 8], "kmax": 6},
    }

    new_recs, hist = [], Counter()
    for tid in T1_TRAIN_TPLS:
        b = BUCKETS[tid]
        made, tries, dup, weak = 0, 0, 0, 0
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
            prof = detour_profile(out["params"])
            if prof is None or prof[0] < args.min_detour:
                weak += 1
                continue
            rec = build_record("T1", tid, out, len(new_recs), "plain", "train",
                               rng, meta_extra={"v8_bucket": "detour_aug",
                                                "detour_steps": prof[0]})
            sid = f"T1-VD-{len(new_recs):05d}"
            rec["sample_id"] = sid
            rec["pair_group"] = sid
            new_recs.append(rec)
            used.add(("T1", h))
            hist[prof[0]] += 1
            made += 1
        print(f"  {tid}: +{made} (tries={tries}, dup={dup}, weak={weak})",
              flush=True)
        if made < args.per_template:
            print(f"[FAIL] {tid} 只生成 {made}/{args.per_template}")
            sys.exit(2)

    print(f"[aug] 新样本 {len(new_recs)} 条,绕行步分布 {dict(sorted(hist.items()))}")
    print(f"[aug] 平均绕行步/题 = {sum(k*v for k,v in hist.items())/len(new_recs):.2f}"
          f"(基线 train 0.42, 深带 2.22)")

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
    for k, v in report.items():
        print(f"  {k}: {'pass' if v['pass'] else 'FAIL'}")
    if not ok:
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_md5 = hashlib.md5(open(os.path.join(args.out, "samples.jsonl"),
                               "rb").read()).hexdigest()

    # 记录增广前后的"绕行步密度"作为本实验的自变量读数。
    # 分母必须是 **forced 步数**(不是总步数):绕行只可能发生在 forced 步上,
    # 用总步数会把 choice 步也算进分母,系统性低估密度。
    def density(rows):
        tot = det = 0
        for r in rows:
            env = T1Env(r["params"])
            acts, _ = canonical_path(r["params"])
            if not acts:
                continue
            s = env.init_state()
            for a in acts:
                keep = keep_actions(env, s)
                if len(keep) == 1:
                    tot += 1
                    if _man(env, env.step(s, keep[0])) > _man(env, s):
                        det += 1
                s = env.step(s, a)
        return det, tot

    d0, t0 = density([r for r in base if r["family"] == "T1"
                      and r["split_role"] == "train"])
    d1, t1_ = density(t1)
    manifest = {
        "seed": args.seed, "n_samples": len(records),
        "counts": dict(Counter(f"{r['family']}/{r['split_role']}"
                               for r in records)),
        "registry_version": registry.REGISTRY_VERSION,
        "base_md5": base_md5, "base_dir": args.base, "samples_md5": out_md5,
        "detour_aug": {"per_template": args.per_template,
                       "min_detour": args.min_detour,
                       "total": len(new_recs),
                       "hist": {str(k): v for k, v in sorted(hist.items())}},
        "detour_density_before": {"det": d0, "steps": t0,
                                  "rate": round(d0 / max(t0, 1), 5)},
        "detour_density_after": {"det": d1, "steps": t1_,
                                 "rate": round(d1 / max(t1_, 1), 5)},
        "note": ("绕行步定向增广: 只提高'正解让曼哈顿+1'的 forced 步密度,"
                 "长度窗口仍 13-15(< ood_len 下界 16),几何构成不变"),
    }
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w",
                             encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(report, open(os.path.join(args.out, "audit_report.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[density] 绕行率 {d0/max(t0,1):.2%} → {d1/max(t1_,1):.2%}")
    print(f"[done] {args.out} md5={out_md5}")


if __name__ == "__main__":
    main()
