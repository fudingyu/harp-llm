# -*- coding: utf-8 -*-
"""N4:2x2 因子设计,分离 gate_nv 的三处改动。

gate_nv 相对 gate_rollout 改了三处:
  (a) 候选唯一时跳过模型前向   -- N2 已证:零贡献
  (b) 禁回访(剔除走到已访问状态的动作)
  (c) rollout 打分从 _rollout_score(早停) 换成 _rollout_score_nv(带 slack)
**(c) 从未单独测过。** 若 0.38 全来自 (c),则"禁回访"的结论要撤回。

四臂(全部 skip_forward=True,与 gate_nv 一致):
  A  score=old  ban=off   <- 等价 gate_rollout
  B  score=nv   ban=off   <- **缺失的那一格**
  C  score=old  ban=on    <- 禁回访的净效应
  D  score=nv   ban=on    <- 等价 gate_nv

判据:
  若 B ≈ D(0.38) ⇒ 提升来自打分函数,禁回访无贡献,主线结论撤回。
  若 B ≈ A(0.32) 且 D > A ⇒ 禁回访有效,与之前结论一致。
  若 A < C < D ⇒ 两者都有贡献,按差值分配。
"""
import json, sys, time
sys.path.insert(0, "/root/harpll_cot_env")
import torch
from harpll.t1_value import (load_model, load_tok, _a_ids, model_action_probs,
                             eval_actions, T1Env, _rollout_score,
                             _rollout_score_nv)

tok = load_tok(); aid = _a_ids(tok)
m = load_model("out_m50r/R", 20261113, "F0", "cuda"); m.eval()
print("[n4] loaded out_m50r/R", flush=True)

recs = [json.loads(l) for l in open("data/ood_len3/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len3" and r["family"] == "T1"]
print(f"[n4] {len(pool)} problems", flush=True)


def man(env, st):
    return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])


def run_arm(rec, max_steps, score_nv, ban):
    env = T1Env(rec["params"])
    s = env.init_state()
    path, seen = [], {s}
    scorer = _rollout_score_nv if score_nv else _rollout_score
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if ban and not env.gate:
            nv = [a for a in legal if env.step(s, a) not in seen]
            if nv:
                cand = nv
        if not env.gate:
            cur = man(env, s)
            m1 = {a: man(env, env.step(s, a)) for a in cand}
            best = min(m1.values())
            if best < cur:
                cand = [a for a in cand if m1[a] == best]
            if len(cand) > 1:
                sc = {x: scorer(env, env.step(s, x)) for x in cand}
                b = max(sc.values())
                tied = [x for x in cand if sc[x] == b]
                if len(tied) < len(cand):
                    cand = tied
        if len(cand) == 1:
            a = cand[0]
        else:
            p = model_action_probs(m, tok, rec, path, "cuda", aid)
            a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        seen.add(s)
        path.append((a, s))
    return [a for a, _ in path]


import os
ARM_MAP = {"A_old_noban": (False, False), "B_nv_noban": (True, False),
           "C_old_ban": (False, True), "D_nv_ban": (True, True)}
sel = os.environ.get("N4_ARM", "")
ARMS = [(k, *v) for k, v in ARM_MAP.items() if not sel or k == sel]

out = {}
for name, snv, ban in ARMS:
    ok = 0; per = []; t0 = time.time()
    for i, r in enumerate(pool):
        ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
        acts = run_arm(r, ms, snv, ban)
        o, _ = eval_actions(r, acts)
        ok += int(o)
        per.append([r["sample_id"], r["template_id"], int(o)])
        if (i + 1) % 25 == 0:
            print(f"[n4] {name} {i+1}/{len(pool)} ok={ok} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    out[name] = {"ok": ok, "n": len(pool), "per": per}
    tm = {}
    for sid, tid, o in per:
        k = tid.split("-")[-2]; tm.setdefault(k, [0, 0]); tm[k][0] += o; tm[k][1] += 1
    print(f"[n4] {name:12s} {ok}/{len(pool)} = {ok/len(pool):.3f}  "
          f"({time.time()-t0:.0f}s)  " + json.dumps(
              {k: f"{v[0]}/{v[1]}" for k, v in sorted(tm.items())},
              ensure_ascii=False), flush=True)

import os as _os
json.dump(out, open(f"out_m50r/n4_{_os.environ.get('N4_ARM','all')}.json", "w"),
          ensure_ascii=False, indent=1)
print("[n4] DONE", flush=True)
