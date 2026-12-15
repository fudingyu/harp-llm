# -*- coding: utf-8 -*-
"""K2 数据:A* 全轨迹 + 后缀截断增广(深带起点)。

核心洞察(K1 的 D' 结论):每步正确率 ~0.96 恒定,45 步累积 → 0.16。
要提升深带,必须提高"每步正确率",而最直接的监督是**在深带状态上
给出正确的下一步**。

后缀截断(零标注成本,数学上严格):
  最短路的后缀仍是最短路。所以把一条 L 步最短路在第 k 步截断:
    新题 = {start: path[k], goal: 原 goal, obstacles: 原障碍}
    新答案 = 原动作[k:]
  这是合法的、最优性不变的"新题",起点落在深带状态分布里。

用法(VPS):
  python -m harpll.gen_b_suffix --src data/t2long,data/t2long2 \
      --out data/bsft --cuts 0.25,0.5,0.75
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from .t1_value import T1Env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/t2long,data/t2long2")
    ap.add_argument("--out", default="data/bsft")
    ap.add_argument("--cuts", default="0.25,0.5,0.75")
    ap.add_argument("--max-per-src", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    cuts = [float(x) for x in args.cuts.split(",")]
    recs_all = []
    for d in args.src.split(","):
        path = os.path.join(d, "samples.jsonl")
        if not os.path.exists(path):
            print(f"[b] skip {path}", flush=True)
            continue
        rs = [json.loads(l) for l in open(path, encoding="utf-8")]
        rs = [r for r in rs if r["family"] == "T1"
              and not r["answer"].get("unreachable")]
        if args.max_per_src:
            rs = rs[:args.max_per_src]
        print(f"[b] {d}: {len(rs)} 题", flush=True)
        recs_all += rs

    out = []
    hist = Counter()
    n_src = 0
    for r in recs_all:
        env = T1Env(r["params"])
        s = env.init_state()
        topt = env.bfs(s)
        acts = r["answer"]["actions"]
        if topt is None or len(acts) != topt:
            continue
        n_src += 1
        # 原题(保留,不加截断)
        out.append(dict(r, sample_id=f"B0-{n_src:05d}",
                        pair_group=f"B0-{n_src:05d}",
                        split_role="train"))
        # 截断题
        for k, c in enumerate(cuts):
            pos = int(round(len(acts) * c))
            if pos < 3 or pos >= len(acts) - 2:
                continue
            # 重放前 pos 步得到新起点
            s2 = env.init_state()
            ok = True
            for a in acts[:pos]:
                if a not in env.legal(s2):
                    ok = False
                    break
                s2 = env.step(s2, a)
            if not ok or env.is_goal(s2):
                continue
            rest = acts[pos:]
            # 校验:剩余仍是最短路
            if env.bfs(s2) != len(rest):
                continue
            p2 = json.loads(json.dumps(r["params"]))
            p2["start"] = [s2[0], s2[1]]
            r2 = json.loads(json.dumps(r))
            r2["params"] = p2
            r2["answer"] = {"actions": rest, "optimal_len": len(rest)}
            r2["struct_id"] = dict(r.get("struct_id") or {},
                                   param_hash=f"{r['struct_id']['param_hash'][:24]}-s{pos}")
            sid = f"BS-{n_src:05d}-{k}"
            r2["sample_id"] = sid
            r2["pair_group"] = sid
            r2["split_role"] = "train"
            out.append(r2)
            hist[len(rest)] += 1

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"n": len(out), "n_src": n_src,
               "len_hist": dict(sorted(hist.items())),
               "cuts": cuts, "src": args.src, "seed": args.seed},
              open(os.path.join(args.out, "manifest.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[b] {args.out}: n={len(out)} (src={n_src}) "
          f"len_hist={dict(sorted(hist.items()))}", flush=True)


if __name__ == "__main__":
    main()
