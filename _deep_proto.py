# -*- coding: utf-8 -*-
"""决定性测量:深带(ood_len3, topt 41-48)上 v8 vs M50 的协议口径。

背景:E1(§36)只在带内(pilot_v8/ood_len, topt 15-30)测了协议,
就得出"数据增益在协议下消失"。但零模型分析显示协议杠杆随带下降:
  带内 rollout 后唯一 55.5% / 中带 54.0% / 深带 40.3%
即协议在深带最弱,而深带恰恰是数据增益(0.08→0.44)所在。

只跑 protocol(自由口径 0.08/0.44 已知)。
顺序执行两模型(CPU 并发会崩),逐题释放。
"""
import gc, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(4)
from harpll.t1_value import (load_model, load_tok, _a_ids, run_gate_rollout,
                             eval_actions)

ARMS = [("v8", "out_v8"), ("m50", "out_s3/_m50root")]
DATA, SPLIT = "data/ood_len3", "ood_len3"
MAX_STEPS = 95

tok = load_tok()
aid = _a_ids(tok)
recs = [json.loads(l) for l in open(DATA + "/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == SPLIT and r["family"] == "T1"]
print(f"[deep] {len(pool)} problems, topt "
      f"{min(r['answer']['optimal_len'] for r in pool)}-"
      f"{max(r['answer']['optimal_len'] for r in pool)}", flush=True)

out = {}
for name, root in ARMS:
    m = load_model(root, 20261113, "F0", "cpu")
    m.eval()
    print(f"[deep] loaded {name} <- {root}", flush=True)
    ok = 0
    per = []
    t0 = time.time()
    for i, r in enumerate(pool):
        try:
            acts = run_gate_rollout(m, tok, r, "cpu", aid, max_steps=MAX_STEPS)
            o, _ = eval_actions(r, acts)
        except Exception as e:
            print(f"[deep] {name} {r['sample_id']} ERR {e}", flush=True)
            o = False
        ok += int(o)
        per.append([r["sample_id"], r["template_id"], int(o)])
        if (i + 1) % 5 == 0:
            gc.collect()
            print(f"[deep] {name} proto {i+1}/{len(pool)} ok={ok} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    out[name] = {"ok": ok, "n": len(pool), "per": per,
                 "sec": round(time.time() - t0)}
    print(f"[deep] {name} PROTO {ok}/{len(pool)} = {ok/len(pool):.3f}", flush=True)
    del m
    gc.collect()

json.dump(out, open("out_calib/deep_proto.json", "w"), ensure_ascii=False, indent=1)
print("[deep] RESULT " + json.dumps(
    {k: [v["ok"], v["n"]] for k, v in out.items()}), flush=True)
for name in out:
    t = {}
    for sid, tid, o in out[name]["per"]:
        t.setdefault(tid, [0, 0])
        t[tid][0] += o
        t[tid][1] += 1
    print(f"[deep] {name} by tmpl " +
          json.dumps({k.split("-")[-2]: f"{v[0]}/{v[1]}"
                      for k, v in sorted(t.items())}, ensure_ascii=False), flush=True)
