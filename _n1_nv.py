# -*- coding: utf-8 -*-
"""N1 实验:门控 + 禁回访(新协议变体)在三带上的效果。

来源:HANDOFF-FORMAT-V2-PROMPT-2026-12-04.md §6.1 第 5 条转化 + 零模型实测。
  零模型 manh_novisit:  带内 0.080 / 深带 0.140
  零模型 nv_rollout:    带内 0.200 / 深带 0.120
  v8 模型:              带内 0.600(free)/0.780(proto) / 深带 0.08/0.10
  ⇒ 深带上,5 行启发式(禁回访)打败 0.8B 模型。

三臂(同一模型,只换推理协议,零训练):
  free        现行自由生成
  gate_rollout 现行协议(项目默认)
  gate_nv      **新**:门控 + 禁回访 + 不早停 rollout

判据(预注册,两个方向都算成功):
  主:深带 gate_nv > gate_rollout(配对 McNemar)
  次:带内 gate_nv 不退化(≥ gate_rollout - 0.04,即不超过 2 题)
  报告:三带 × 三臂全表;深带按模板拆解

⚠ 口径纪律:
  - gate_nv 与 gate_rollout 都是**零 oracle**的纯符号协议,可与自由生成同表。
  - 若 gate_nv 有效,必须追加"同义表述/随机化"鲁棒性检查(§6.2 第 3 条)。
"""
import argparse, gc, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(4)
from harpll.t1_value import (load_model, load_tok, _a_ids, run_filter,
                             run_gate_rollout, run_gate_nv, eval_actions)

BANDS = [("in", "data/pilot_v8", "ood_len"),
         ("deep", "data/ood_len3", "ood_len3")]

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--max-steps", type=int, default=110)
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--arms", default="free,gate_rollout,gate_nv")
ap.add_argument("--bands", default="in,deep")
args = ap.parse_args()

tok = load_tok()
aid = _a_ids(tok)
m = load_model(args.root, 20261113, "F0", "cpu")
m.eval()
print(f"[n1:{args.tag}] loaded {args.root}", flush=True)

ARM_FN = {"free": run_filter, "gate_rollout": run_gate_rollout,
          "gate_nv": run_gate_nv}
arms = [a for a in args.arms.split(",") if a in ARM_FN]
bands = [b for b in BANDS if b[0] in args.bands.split(",")]

out = {"root": args.root, "tag": args.tag, "bands": {}}
for bname, ddir, split in bands:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    if args.n:
        pool = pool[:args.n]
    print(f"\n[n1:{args.tag}] == {bname} n={len(pool)}", flush=True)
    out["bands"][bname] = {}
    for arm in arms:
        fn = ARM_FN[arm]
        ok = 0
        per = []
        t0 = time.time()
        for i, r in enumerate(pool):
            try:
                acts = fn(m, tok, r, "cpu", aid, max_steps=args.max_steps)
                o, _ = eval_actions(r, acts)
            except Exception as e:
                print(f"[n1:{args.tag}] {bname}/{arm} {r['sample_id']} ERR {e}",
                      flush=True)
                o = False
            ok += int(o)
            per.append([r["sample_id"], r["template_id"], int(o)])
            if (i + 1) % 10 == 0:
                gc.collect()
                print(f"[n1:{args.tag}] {bname} {arm} {i+1}/{len(pool)} ok={ok} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        out["bands"][bname][arm] = {"ok": ok, "n": len(pool), "per": per,
                                    "sec": round(time.time() - t0)}
        print(f"[n1:{args.tag}] {bname} {arm:14s} {ok}/{len(pool)} = "
              f"{ok/len(pool):.3f}  ({time.time()-t0:.0f}s)", flush=True)
        tm = {}
        for sid, tid, o in per:
            tm.setdefault(tid, [0, 0])
            tm[tid][0] += o
            tm[tid][1] += 1
        print(f"[n1:{args.tag}] {bname} {arm} by tmpl " + json.dumps(
            {k.split("-")[-2]: f"{v[0]}/{v[1]}" for k, v in sorted(tm.items())},
            ensure_ascii=False), flush=True)

os.makedirs("out_calib", exist_ok=True)
json.dump(out, open(f"out_calib/n1_{args.tag}.json", "w"),
          ensure_ascii=False, indent=1)
print(f"\n[n1:{args.tag}] DONE -> out_calib/n1_{args.tag}.json", flush=True)
