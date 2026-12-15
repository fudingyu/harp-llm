# -*- coding: utf-8 -*-
"""N1(精简版):只跑 gate_nv,与已有读数对比。

已有读数(同模型同题,勿重跑):
  M50 带内: free 28/50=0.560, gate_rollout 37/50=0.740
  M50 深带: free 22/50=0.440   (§29)
  v8  深带: free 0.08, gate_rollout 40题 4/40=0.100 (§40)

本次只补: gate_nv 在三带的读数。
⚠ free 臂不重跑 —— 振荡型失败会走满 max_steps,单题 6 分钟,且已有读数。

判据:
  主:深带 gate_nv > 0.10(v8 的协议值)且 > 0.44(M50 的自由值)—— 两个都要看
  次:带内 gate_nv ≥ 0.70(不低于 gate_rollout 的 0.740 超过 2 题)
"""
import argparse, gc, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(6)
from harpll.t1_value import (load_model, load_tok, _a_ids,
                             run_gate_rollout, run_gate_nv, eval_actions)

BANDS = [("in", "data/pilot_v8", "ood_len"),
         ("deep", "data/ood_len3", "ood_len3")]

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--max-steps", type=int, default=110)
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--bands", default="in,deep")
ap.add_argument("--arms", default="gate_nv")
args = ap.parse_args()

tok = load_tok()
aid = _a_ids(tok)
m = load_model(args.root, 20261113, "F0", "cpu")
m.eval()
print(f"[n1b:{args.tag}] loaded {args.root}", flush=True)

ARM_FN = {"gate_rollout": run_gate_rollout, "gate_nv": run_gate_nv}
arms = [a for a in args.arms.split(",") if a in ARM_FN]
bands = [b for b in BANDS if b[0] in args.bands.split(",")]

out = {"root": args.root, "tag": args.tag, "bands": {}}
for bname, ddir, split in bands:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    if args.n:
        pool = pool[:args.n]
    print(f"\n[n1b:{args.tag}] == {bname} n={len(pool)}", flush=True)
    out["bands"][bname] = {}
    for arm in arms:
        fn = ARM_FN[arm]
        ok = 0
        per = []
        t0 = time.time()
        for i, r in enumerate(pool):
            # 自适应步数上限:topt 的 1.6 倍(至少 40)。失败题若走满上限,
            # 单题在 CPU 上要 6 分钟;按 topt 缩放把总时长压到可接受。
            ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
            try:
                acts = fn(m, tok, r, "cpu", aid, max_steps=ms)
                o, _ = eval_actions(r, acts)
            except Exception as e:
                print(f"[n1b:{args.tag}] {bname}/{arm} {r['sample_id']} ERR {e}",
                      flush=True)
                o = False
            ok += int(o)
            per.append([r["sample_id"], r["template_id"], int(o)])
            if (i + 1) % 5 == 0:
                gc.collect()
                print(f"[n1b:{args.tag}] {bname} {arm} {i+1}/{len(pool)} ok={ok} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        out["bands"][bname][arm] = {"ok": ok, "n": len(pool), "per": per,
                                    "sec": round(time.time() - t0)}
        print(f"[n1b:{args.tag}] {bname} {arm:14s} {ok}/{len(pool)} = "
              f"{ok/len(pool):.3f}  ({time.time()-t0:.0f}s)", flush=True)
        tm = {}
        for x in per:
            tm.setdefault(x[1], [0, 0])
            tm[x[1]][0] += x[2]
            tm[x[1]][1] += 1
        print(f"[n1b:{args.tag}] {bname} {arm} by tmpl " + json.dumps(
            {k.split("-")[-2]: f"{v[0]}/{v[1]}" for k, v in sorted(tm.items())},
            ensure_ascii=False), flush=True)

os.makedirs("out_calib", exist_ok=True)
json.dump(out, open(f"out_calib/n1b_{args.tag}.json", "w"),
          ensure_ascii=False, indent=1)
print(f"\n[n1b:{args.tag}] DONE", flush=True)
