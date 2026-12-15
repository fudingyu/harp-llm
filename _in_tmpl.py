# -*- coding: utf-8 -*-
"""补测:gate_rollout 在带内的逐模板读数(M50)。

缺口:已知 gate_rollout 带内总 37/50(§42.1 引的历史值),
     gate_nv 带内 17/50 且逐模板已知(gate 8/10, corridor 6/20, rooms 3/20)。
但 gate_rollout 的**逐模板**从未测过 ⇒ 无法判断 40pp 损失落在哪个模板。

⚠ 性能:gate_rollout 每步都算模型前向,带内 30 步题约 100-400s/题。
   用 skip_forward=True(已证明等价,§43.3)把单题压到 ~10s。
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(6)
from harpll.t1_value import (load_model, load_tok, _a_ids, run_gate_rollout,
                             eval_actions)

tok = load_tok()
aid = _a_ids(tok)
m = load_model("out_s3/_m50root", 20261113, "F0", "cpu")
m.eval()
print("[in-tmpl] loaded", flush=True)

recs = [json.loads(l) for l in open("data/pilot_v8/samples.jsonl",
                                    encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len" and r["family"] == "T1"]
print(f"[in-tmpl] {len(pool)} problems", flush=True)

ok = 0
per = []
t0 = time.time()
for i, r in enumerate(pool):
    ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
    acts = run_gate_rollout(m, tok, r, "cpu", aid, ms, skip_forward=True)
    o, _ = eval_actions(r, acts)
    ok += int(o)
    per.append([r["sample_id"], r["template_id"], int(o)])
    if (i + 1) % 10 == 0:
        print(f"[in-tmpl] {i+1}/{len(pool)} ok={ok} ({time.time()-t0:.0f}s)",
              flush=True)

print(f"[in-tmpl] gate_rollout 带内 {ok}/{len(pool)} = {ok/len(pool):.3f}",
      flush=True)
tm = {}
for sid, tid, o in per:
    k = tid.split("-")[-2]
    tm.setdefault(k, [0, 0])
    tm[k][0] += o
    tm[k][1] += 1
print("[in-tmpl] by tmpl " + json.dumps(
    {k: f"{v[0]}/{v[1]}" for k, v in sorted(tm.items())}, ensure_ascii=False),
    flush=True)
json.dump(per, open("out_calib/in_tmpl_rollout.json", "w"),
          ensure_ascii=False, indent=1)
print("[in-tmpl] DONE", flush=True)
