# -*- coding: utf-8 -*-
"""E1: 协议校准 —— M50 / v8 / BEST 在自由生成 vs gate-rollout 下各多少。

背景:AB 报告 §6.6 记载 v8+协议 = 120/150 = 0.80(三种子),
而我这一轮一直用自由生成口径(M50=0.56)。
本脚本在**同一份数据、同一批题**上直接对比两个口径。

用法:
  python _calib.py --root out_s3/_m50root --n 50 --splits ood_len,ood_len2,ood_len3
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from harpll.t1_value import (load_model, load_tok, _a_ids, run_gate_rollout,
                             run_filter, eval_actions)

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--splits", default="ood_len")
ap.add_argument("--data", default="data/pilot_v8")
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default="")
args = ap.parse_args()

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, 20261113, "F0", args.device)
print(f"[calib] {args.root} loaded", flush=True)

specs = {"ood_len": "data/pilot_v8", "ood_len2": "data/ood_len2",
         "ood_len3": "data/ood_len3"}
res = {}
for sp in args.splits.split(","):
    recs = [json.loads(l) for l in
            open(specs[sp] + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == sp and r["family"] == "T1"]
    if args.n: pool = pool[:args.n]
    row = {}
    for name, fn in [("free", run_filter), ("protocol", run_gate_rollout)]:
        t0 = time.time(); ok = 0
        for i, r in enumerate(pool):
            acts = fn(m, tok, r, args.device, aid, max_steps=90)
            o, _ = eval_actions(r, acts)
            ok += int(o)
            if (i+1) % 10 == 0:
                print(f"[calib] {sp} {name} {i+1}/{len(pool)} ok={ok} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        row[name] = (ok, len(pool))
        print(f"[calib] {sp} {name}: {ok}/{len(pool)} = {ok/max(len(pool),1):.3f}",
              flush=True)
    res[sp] = row
print("[calib] RESULT", json.dumps(res, ensure_ascii=False), flush=True)
if args.out:
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
