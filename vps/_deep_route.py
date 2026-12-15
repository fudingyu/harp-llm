# -*- coding: utf-8 -*-
"""深带(ood_len3)双口径,单模型。GPU 版。

用法:
  python _deep_one.py <root> <tag> [--free]
背景见 docs/SECOND-OPINION-ASSESSMENT-2026-12-03.md §38:
E1 只在带内(15-30)测了协议,深带(41-48)从未测过。
"""
import argparse, json, os, sys, time
sys.path.insert(0, "/root/harpll_cot_env")
import torch
from harpll.t1_value import (load_model, load_tok, _a_ids, run_gate_rollout,
                             run_gate_nv, run_filter, eval_actions)

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("tag")
ap.add_argument("--data", default="data/ood_len3")
ap.add_argument("--split", default="ood_len3")
ap.add_argument("--max-steps", type=int, default=95)
ap.add_argument("--free", action="store_true")
ap.add_argument("--n", type=int, default=0)
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = load_tok()
aid = _a_ids(tok)
m = load_model(args.root, 20261113, "F0", dev)
m.eval()
print(f"[deep:{args.tag}] loaded {args.root} on {dev}", flush=True)

recs = [json.loads(l) for l in open(args.data + "/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == args.split and r["family"] == "T1"]
if args.n:
    pool = pool[:args.n]
print(f"[deep:{args.tag}] {len(pool)} problems topt "
      f"{min(r['answer']['optimal_len'] for r in pool)}-"
      f"{max(r['answer']['optimal_len'] for r in pool)}", flush=True)

def routed(m, tok, r, dev, aid, max_steps):
    """模板路由:rooms 用禁回访(振荡率 44%),其余用默认协议。
    依据 §42.2:rooms 振荡 44.2% / corridor 14.8% / gate 4.3%。"""
    tmpl = r["template_id"]
    if "rooms" in tmpl:
        return run_gate_nv(m, tok, r, dev, aid, max_steps)
    return run_gate_rollout(m, tok, r, dev, aid, max_steps)


modes = [("routed", routed)]
if args.free:
    modes.insert(0, ("free", run_filter))

out = {"root": args.root, "tag": args.tag, "n": len(pool), "modes": {}}
for name, fn in modes:
    ok = 0
    per = []
    t0 = time.time()
    for i, r in enumerate(pool):
        try:
            ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
            acts = fn(m, tok, r, dev, aid, max_steps=ms)
            o, _ = eval_actions(r, acts)
        except Exception as e:
            print(f"[deep:{args.tag}] {name} {r['sample_id']} ERR {e}", flush=True)
            o = False
        ok += int(o)
        per.append([r["sample_id"], r["template_id"], int(o)])
        if (i + 1) % 10 == 0:
            print(f"[deep:{args.tag}] {name} {i+1}/{len(pool)} ok={ok} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    out["modes"][name] = {"ok": ok, "n": len(pool), "per": per,
                          "sec": round(time.time() - t0)}
    print(f"[deep:{args.tag}] {name.upper()} {ok}/{len(pool)} = "
          f"{ok/len(pool):.3f}  ({time.time()-t0:.0f}s)", flush=True)

    tmpl = {}
    for sid, tid, o in per:
        tmpl.setdefault(tid, [0, 0])
        tmpl[tid][0] += o
        tmpl[tid][1] += 1
    print(f"[deep:{args.tag}] {name} by tmpl " + json.dumps(
        {k.split("-")[-2]: f"{v[0]}/{v[1]}" for k, v in sorted(tmpl.items())},
        ensure_ascii=False), flush=True)

os.makedirs("out_calib", exist_ok=True)
json.dump(out, open(f"out_calib/deep_{args.tag}.json", "w"),
          ensure_ascii=False, indent=1)
print("[deep] DONE", flush=True)
