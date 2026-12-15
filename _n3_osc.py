# -*- coding: utf-8 -*-
"""N3:振荡触发的自适应禁回访,带内 + 深带。

判据(预注册):
  主:带内 osc ≥ 0.70(不掉,对照 gate_rollout 0.740 / gate_nv 0.340)
  主:深带 rooms ≥ 3/17(保住 gate_nv 的 +3 收益)
  次:深带总 ≥ 0.32(不低于 gate_rollout)

三臂已有基线(同模型 M50):
  带内:gate_rollout 37/50=0.740, gate_nv 17/50=0.340
  深带(M50r):gate_rollout 16/50=0.320, gate_nv 19/50=0.380
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(6)
from harpll.t1_value import (load_model, load_tok, _a_ids, run_gate_osc,
                             eval_actions)

BANDS = [("in", "data/pilot_v8", "ood_len"),
         ("deep", "data/ood_len3", "ood_len3")]

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="out_s3/_m50root")
ap.add_argument("--tag", default="m50")
ap.add_argument("--bands", default="in,deep")
ap.add_argument("--window", type=int, default=6)
args = ap.parse_args()

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, 20261113, "F0", "cpu"); m.eval()
print(f"[n3:{args.tag}] loaded {args.root} window={args.window}", flush=True)

out = {}
for bname, ddir, split in BANDS:
    if bname not in args.bands.split(","):
        continue
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    print(f"\n[n3:{args.tag}] == {bname} n={len(pool)}", flush=True)
    ok = 0; per = []; t0 = time.time()
    for i, r in enumerate(pool):
        ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
        acts = run_gate_osc(m, tok, r, "cpu", aid, ms, window=args.window)
        o, _ = eval_actions(r, acts)
        ok += int(o)
        per.append([r["sample_id"], r["template_id"], int(o)])
        if (i + 1) % 10 == 0:
            print(f"[n3:{args.tag}] {bname} {i+1}/{len(pool)} ok={ok} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    out[bname] = {"ok": ok, "n": len(pool), "per": per,
                  "sec": round(time.time() - t0)}
    print(f"[n3:{args.tag}] {bname} osc {ok}/{len(pool)} = {ok/len(pool):.3f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    tm = {}
    for sid, tid, o in per:
        k = tid.split("-")[-2]; tm.setdefault(k, [0, 0]); tm[k][0] += o; tm[k][1] += 1
    print(f"[n3:{args.tag}] {bname} by tmpl " + json.dumps(
        {k: f"{v[0]}/{v[1]}" for k, v in sorted(tm.items())}, ensure_ascii=False),
        flush=True)

os.makedirs("out_calib", exist_ok=True)
json.dump(out, open(f"out_calib/n3_{args.tag}.json", "w"),
          ensure_ascii=False, indent=1)
print(f"\n[n3:{args.tag}] DONE", flush=True)
