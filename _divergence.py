# -*- coding: utf-8 -*-
"""定位 gate_nv 带内掉 20 题的机制。

已知:
  - 禁回访在 gold 路径上零额外损伤(_attr_fix.py: 0.00%)
  - 带内 gate_rollout 37/50 vs gate_nv 17/50
⇒ 20 题差异不可能来自"删掉 gold 动作"。只能来自"路径选择不同"。

做法:对每题跑两条路径(gate_rollout / gate_nv),记录:
  - 首个分歧步:两臂选了不同动作的步
  - 分歧时 gate_rollout 是否选对
  - 分歧后 gate_nv 是否再也回不来
目的:判断 gate_nv 的损失是"选错了分支"还是"选对了但后面走不下去"。
"""
import json, sys
sys.path.insert(0, ".")
import torch
torch.set_num_threads(6)
from harpll.t1_value import (load_model, load_tok, _a_ids, model_action_probs,
                             eval_actions, T1Env, _rollout_score_nv)

tok = load_tok(); aid = _a_ids(tok)
m = load_model("out_s3/_m50root", 20261113, "F0", "cpu"); m.eval()
print("[div] loaded", flush=True)

recs = [json.loads(l) for l in open("data/pilot_v8/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len" and r["family"] == "T1"]


def man(env, st):
    return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])


def trace(env, rec, ban, max_steps):
    s = env.init_state()
    path, seen = [], {s}
    while len(path) < max_steps:
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if ban:
            nv = [a for a in legal if env.step(s, a) not in seen]
            if nv:
                cand = nv
        if not env.gate:
            cur = man(env, s)
            m1 = {a: man(env, env.step(s, a)) for a in cand}
            b = min(m1.values())
            if b < cur:
                cand = [a for a in cand if m1[a] == b]
            if len(cand) > 1:
                sc = {x: _rollout_score_nv(env, env.step(s, x)) for x in cand}
                bb = max(sc.values())
                tied = [x for x in cand if sc[x] == bb]
                if len(tied) < len(cand):
                    cand = tied
        if len(cand) == 1:
            a = cand[0]
        else:
            p = model_action_probs(m, tok, rec, path, "cpu", aid)
            a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        seen.add(s)
        path.append((a, s))
    return [a for a, _ in path]


stats = {"both_ok": 0, "roll_only": 0, "nv_only": 0, "both_fail": 0}
div_cases = []
for r in pool:
    env = T1Env(r["params"])
    ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
    a1 = trace(env, r, False, ms)
    a2 = trace(env, r, True, ms)
    o1, _ = eval_actions(r, a1)
    o2, _ = eval_actions(r, a2)
    if o1 and o2:
        stats["both_ok"] += 1
    elif o1:
        stats["roll_only"] += 1
        # 找首个分歧
        d = next((i for i in range(min(len(a1), len(a2))) if a1[i] != a2[i]), None)
        div_cases.append((r["sample_id"], r["template_id"].split("-")[-2],
                          r["answer"]["optimal_len"], len(a1), len(a2), d))
    elif o2:
        stats["nv_only"] += 1
    else:
        stats["both_fail"] += 1

print(f"[div] {stats}", flush=True)
print(f"[div] gate_rollout 独有成功的 {len(div_cases)} 题:", flush=True)
for x in div_cases[:20]:
    print(f"   {x[0]} {x[1]:9s} topt={x[2]:2d} len(roll)={x[3]:3d} "
          f"len(nv)={x[4]:3d} 首分歧步={x[5]}", flush=True)
