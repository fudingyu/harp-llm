# -*- coding: utf-8 -*-
"""补测:M50 深带 free 逐模板(验证 corridor 上自由生成是否也优于协议)。

M50r 上:free corridor 7/17 vs 协议 2/17(-5)。
若 M50 上同样成立 ⇒ 结论可跨模型,分层协议有据。
若 M50 上不成立 ⇒ M50r 的 corridor 优势是单模型噪声。
"""
import json, sys, time
sys.path.insert(0, ".")
import torch
torch.set_num_threads(6)
from harpll.t1_value import load_model, load_tok, _a_ids, run_filter, eval_actions

tok = load_tok(); aid = _a_ids(tok)
m = load_model("out_s3/_m50root", 20261113, "F0", "cpu"); m.eval()
print("[m50free] loaded", flush=True)
recs = [json.loads(l) for l in open("data/ood_len3/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len3" and r["family"] == "T1"
        and "corridor" in r["template_id"]]
ok = 0; per = []; t0 = time.time()
for i, r in enumerate(pool):
    ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
    acts = run_filter(m, tok, r, "cpu", aid, max_steps=ms)
    o, _ = eval_actions(r, acts)
    ok += int(o)
    per.append([r["sample_id"], r["template_id"], int(o)])
    if (i + 1) % 10 == 0:
        print(f"[m50free] {i+1}/{len(pool)} ok={ok} ({time.time()-t0:.0f}s)", flush=True)
print(f"[m50free] free 深带 {ok}/{len(pool)} = {ok/len(pool):.3f}", flush=True)
tm = {}
for sid, tid, o in per:
    k = tid.split("-")[-2]; tm.setdefault(k, [0,0]); tm[k][0] += o; tm[k][1] += 1
print("[m50free] by tmpl " + json.dumps({k: f"{v[0]}/{v[1]}" for k,v in sorted(tm.items())},
                                        ensure_ascii=False), flush=True)
json.dump(per, open("out_calib/m50_free_deep.json","w"), ensure_ascii=False, indent=1)
print("[m50free] DONE", flush=True)
