# -*- coding: utf-8 -*-
"""把三个评测带目录合并成一份(供 _e12_rollout --data-dir 用,按 split_role 自动分带)。

用法: python _e17_merge.py --out data/e17_eval_orig --dirs data/pilot_v8_g2d data/ood_len2_g2d data/ood_len3_g2d
"""
import argparse, json, os
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--dirs", nargs="+", required=True)
ap.add_argument("--roles", nargs="*", default=["ood_len", "ood_len2", "ood_len3"])
args = ap.parse_args()
out = []
for d in args.dirs:
    p = os.path.join(d, "samples.jsonl") if os.path.isdir(d) else d
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r.get("family") == "T1" and r.get("split_role") in args.roles:
            out.append(r)
os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "samples.jsonl"), "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
import collections
print(f"[merge] {args.out}: {len(out)} 条 {dict(collections.Counter(r['split_role'] for r in out))}")
