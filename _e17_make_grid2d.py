# -*- coding: utf-8 -*-
"""给 T1 记录加一个 2D 网格视角 `nl_grid2d`,其余视角与字段原样保留。

用法: python _e17_make_grid2d.py --src data/mix_M50_d4 --out data/mix_M50_d4_g2d
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.render_grid2d import grid_text

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
args = ap.parse_args()
src = os.path.join(args.src, "samples.jsonl") if os.path.isdir(args.src) else args.src
recs = [json.loads(l) for l in open(src, encoding="utf-8")]
n = 0
for r in recs:
    if r.get("family") != "T1":
        continue
    r["views"]["nl_grid2d"] = grid_text(r["params"])
    n += 1
os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "samples.jsonl"), "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[g2d] {os.path.basename(os.path.dirname(args.out) or args.out)}: 记录 {len(recs)}, 加权限 T1 {n} -> {args.out}")
