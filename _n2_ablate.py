# -*- coding: utf-8 -*-
"""N2 消融:拆开 gate_nv 的两个改动,看 0.420 各由谁贡献。

gate_nv 相对 gate_rollout 有两处改动:
  (a) 候选唯一时**跳过模型前向** —— 原本模型可能选错唯一候选
  (b) **禁回访** —— 剔除走到已访问状态的动作

三臂(深带,50 题,同一模型 M50):
  gate_rollout        基线(每步都算模型概率,不禁回访)
  gate_rollout_skip   仅 (a):跳过前向,不禁回访
  gate_nv             (a)+(b)

判据:
  若 skip 臂 ≈ 0.42 ⇒ 提升主要来自 (a),禁回访无贡献 ⇒ 结论要改写。
  若 skip 臂 ≈ 0.10 且 nv ≈ 0.42 ⇒ 提升来自 (b) 禁回访,结论成立。
  若中间 ⇒ 两者都有贡献,按差值分配。
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(6)
from harpll.t1_value import (load_model, load_tok, _a_ids, run_gate_rollout,
                             run_gate_nv, eval_actions)

DATA, SPLIT = "data/ood_len3", "ood_len3"
tok = load_tok()
aid = _a_ids(tok)
m = load_model("out_s3/_m50root", 20261113, "F0", "cpu")
m.eval()
print("[n2] loaded", flush=True)

recs = [json.loads(l) for l in open(DATA + "/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == SPLIT and r["family"] == "T1"]
print(f"[n2] {len(pool)} problems", flush=True)

# 基线 gate_rollout 已有读数(§40: 深带 40 题 4/40=0.100;§42.1 带内 37/50)
# 且它单题 430s(每步都算模型前向) —— 不重跑。
# gate_nv 也已有(§42: 深带 21/50=0.420)。只补缺的那一臂。
ARMS = [
    ("gate_rollout_skip",
     lambda r, ms: run_gate_rollout(m, tok, r, "cpu", aid, ms, skip_forward=True)),
]

out = {}
for name, fn in ARMS:
    ok = 0
    per = []
    t0 = time.time()
    for i, r in enumerate(pool):
        ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
        try:
            acts = fn(r, ms)
            o, _ = eval_actions(r, acts)
        except Exception as e:
            print(f"[n2] {name} {r['sample_id']} ERR {e}", flush=True)
            o = False
        ok += int(o)
        per.append([r["sample_id"], r["template_id"], int(o)])
        if (i + 1) % 10 == 0:
            print(f"[n2] {name} {i+1}/{len(pool)} ok={ok} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    out[name] = {"ok": ok, "n": len(pool), "per": per,
                 "sec": round(time.time() - t0)}
    tm = {}
    for sid, tid, o in per:
        k = tid.split("-")[-2]
        tm.setdefault(k, [0, 0])
        tm[k][0] += o
        tm[k][1] += 1
    print(f"[n2] {name:20s} {ok}/{len(pool)} = {ok/len(pool):.3f}  "
          f"({time.time()-t0:.0f}s)  " +
          json.dumps({k: f"{v[0]}/{v[1]}" for k, v in sorted(tm.items())},
                     ensure_ascii=False), flush=True)

json.dump(out, open("out_calib/n2_ablation.json", "w"),
          ensure_ascii=False, indent=1)
print("[n2] DONE", flush=True)
