import json, sys, time
sys.path.insert(0, "/root/harpll_cot_env")
import torch
from harpll.t1_value import (load_model, load_tok, _a_ids, eval_actions,
                             run_gate_rollout)
tok = load_tok(); aid = _a_ids(tok)
m = load_model("out_m50r/R", 20261113, "F0", "cuda"); m.eval()
recs = [json.loads(l) for l in open("data/pilot_v8/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len" and r["family"] == "T1"]
ok = 0; per = []; t0 = time.time()
for i, r in enumerate(pool):
    ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
    acts = run_gate_rollout(m, tok, r, "cuda", aid, ms)
    o, _ = eval_actions(r, acts); ok += int(o)
    per.append([r["sample_id"], r["template_id"], int(o)])
print("official gate_rollout in-band:", ok, "/", len(pool), "=", round(ok/len(pool),3),
      f"({time.time()-t0:.0f}s)")
tm = {}
for sid, tid, o in per:
    k = tid.split("-")[-2]; tm.setdefault(k,[0,0]); tm[k][0]+=o; tm[k][1]+=1
print({k:f"{v[0]}/{v[1]}" for k,v in sorted(tm.items())})
