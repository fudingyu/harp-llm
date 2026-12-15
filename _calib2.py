# -*- coding: utf-8 -*-
"""CPU 低内存版协议校准:单进程、减 max_steps、逐题释放。"""
import argparse, gc, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(4)
from harpll.t1_value import (load_model, load_tok, _a_ids, run_gate_rollout,
                             run_filter, eval_actions)

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--split", default="ood_len3")
ap.add_argument("--data", default="data/ood_len3")
ap.add_argument("--max-steps", type=int, default=70)
ap.add_argument("--out", default="")
args = ap.parse_args()

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, 20261113, "F0", "cpu")
m.eval()
print(f"[c2] loaded {args.root}", flush=True)

recs = [json.loads(l) for l in open(args.data + "/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == args.split and r["family"] == "T1"][:args.n]
res = {}
for name, fn in [("free", run_filter), ("protocol", run_gate_rollout)]:
    ok = 0; t0 = time.time()
    for i, r in enumerate(pool):
        try:
            acts = fn(m, tok, r, "cpu", aid, max_steps=args.max_steps)
            o, _ = eval_actions(r, acts)
            ok += int(o)
        except Exception as e:
            print(f"[c2] {name} {r['sample_id']} ERR {e}", flush=True)
        if (i+1) % 5 == 0:
            gc.collect()
            print(f"[c2] {args.split} {name} {i+1}/{len(pool)} ok={ok} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    res[name] = [ok, len(pool)]
    print(f"[c2] {args.split} {name}: {ok}/{len(pool)} = {ok/max(len(pool),1):.3f}",
          flush=True)
print("[c2] RESULT " + json.dumps(res), flush=True)
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
