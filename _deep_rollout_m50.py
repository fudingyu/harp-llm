# -*- coding: utf-8 -*-
"""补测:M50 深带 gate_rollout 完整 50 题(自适应步数 + skip_forward)。

背景:三个读数互相矛盾 ——
  §37 引用 22/50 = 0.440(corridor 6/17, gate 15/16, rooms 1/17)
  §40 实测 4/40  = 0.100(固定 max_steps=95,40 题截断)
  M50r 实测 16/50 = 0.320
必须用同一设置重测 M50,才能与 gate_nv(21/50) 同题对比。
"""
import json, sys, time
sys.path.insert(0, ".")
import torch
torch.set_num_threads(6)
from harpll.t1_value import (load_model, load_tok, _a_ids, run_gate_rollout,
                             eval_actions)

tok = load_tok(); aid = _a_ids(tok)
m = load_model("out_s3/_m50root", 20261113, "F0", "cpu"); m.eval()
print("[dr] loaded", flush=True)
recs = [json.loads(l) for l in open("data/ood_len3/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len3" and r["family"] == "T1"]
ok = 0; per = []; t0 = time.time()
for i, r in enumerate(pool):
    ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
    acts = run_gate_rollout(m, tok, r, "cpu", aid, ms, skip_forward=True)
    o, _ = eval_actions(r, acts)
    ok += int(o)
    per.append([r["sample_id"], r["template_id"], int(o)])
    if (i + 1) % 10 == 0:
        print(f"[dr] {i+1}/{len(pool)} ok={ok} ({time.time()-t0:.0f}s)", flush=True)
print(f"[dr] gate_rollout 深带 {ok}/{len(pool)} = {ok/len(pool):.3f}", flush=True)
tm = {}
for sid, tid, o in per:
    k = tid.split("-")[-2]; tm.setdefault(k, [0,0]); tm[k][0] += o; tm[k][1] += 1
print("[dr] by tmpl " + json.dumps({k: f"{v[0]}/{v[1]}" for k,v in sorted(tm.items())},
                                   ensure_ascii=False), flush=True)
json.dump(per, open("out_calib/deep_tmpl_rollout_m50.json","w"), ensure_ascii=False, indent=1)
print("[dr] DONE", flush=True)
