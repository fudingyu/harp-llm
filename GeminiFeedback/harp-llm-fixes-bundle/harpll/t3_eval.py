# -*- coding: utf-8 -*-
"""T3 终评:最终 ckpt 在 ood_len / ood_len2 / ood_len3 上的无门控 greedy。

用法(VPS):
  python -m harpll.t3_eval --root out_t3 --seed 20261113 \
      --out out_t3/t3_eval.json
"""
from __future__ import annotations

import argparse
import json
import os

from .t1_value import load_model, load_tok, _a_ids
from .train_t3_grpo import eval_greedy, eval_passk

SPECS = [
    ("ood_len", "data/pilot_v8"),
    ("ood_len2", "data/ood_len2"),
    ("ood_len3", "data/ood_len3"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out_t3")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--passk", type=int, default=0,
                    help="每 split 附带动作级 pass@k(0=关)")
    ap.add_argument("--summary-every", type=int, default=0,
                    help="每 N 步插入状态摘要(0=历史口径)")
    ap.add_argument("--rel-format", action="store_true",
                    help="步骤行用 '还剩 d 步'(BFS 距离)代替绝对步号;须与训练格式一致")
    ap.add_argument("--chunk", type=int, default=0,
                    help=">0 时每 chunk 步插入 [重规划](实验 9);须与训练端同值")
    ap.add_argument("--view", default="",
                    help="强制视角(如 S3 的 nl_frontier);须与训练端同值")
    ap.add_argument("--frontier-layers", type=int, default=0,
                    help=">0 时前沿表只列前 k 层;须与训练端 --max-layers 同值")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = load_model(args.root, args.seed, args.cond, args.device)
    tok = load_tok()
    aid = _a_ids(tok)
    out = {"root": args.root, "seed": args.seed, "cond": args.cond,
           "summary_every": args.summary_every,
           "rel_format": args.rel_format, "rows": []}
    for split, data in SPECS:
        path = os.path.join(data, "samples.jsonl")
        with open(path, encoding="utf-8") as f:
            recs = [json.loads(l) for l in f]
        pool = [r for r in recs
                if r["split_role"] == split and r["family"] == "T1"]
        r = eval_greedy(m, tok, aid, pool, args.device,
                        summary_every=args.summary_every,
                        rel=args.rel_format, replan=args.chunk,
                        view=args.view,
                        frontier_layers=args.frontier_layers)
        r["split"] = split
        if args.passk > 0:
            r["passk"] = eval_passk(m, tok, aid, pool, args.device,
                                    args.passk, view=args.view,
                                    rel=args.rel_format, replan=args.chunk,
                                    frontier_layers=args.frontier_layers)
            print(f"[t3eval] {split} pass@{args.passk}: {r['passk']}",
                  flush=True)
        out["rows"].append(r)
        print(f"[t3eval] {split}: {r}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[t3eval] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
