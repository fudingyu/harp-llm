# -*- coding: utf-8 -*-
"""诊断:A 臂(我的重写)与官方 run_gate_rollout 为何差 4 倍?

A 臂 25 题 2/25=0.08;官方 run_gate_rollout 50 题 16/50=0.32。
若在同一进程、同一模型上跑两者,差异就只能是实现不等价。
"""
import json, sys, time
sys.path.insert(0, "/root/harpll_cot_env")
import torch
from harpll.t1_value import (load_model, load_tok, _a_ids, model_action_probs,
                             eval_actions, T1Env, _rollout_score,
                             run_gate_rollout)

tok = load_tok(); aid = _a_ids(tok)
m = load_model("out_m50r/R", 20261113, "F0", "cuda"); m.eval()
print("[cmp] loaded", flush=True)

recs = [json.loads(l) for l in open("data/ood_len3/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len3" and r["family"] == "T1"]


def man(env, st):
    return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])


def my_arm(rec, max_steps, force_forward):
    """force_forward=True 时无条件算模型概率(等价官方默认行为)。"""
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if not env.gate:
            cur = man(env, s)
            m1 = {a: man(env, env.step(s, a)) for a in legal}
            best = min(m1.values())
            if best < cur:
                cand = [a for a in legal if m1[a] == best]
            if len(cand) > 1:
                sc = {x: _rollout_score(env, env.step(s, x)) for x in cand}
                b = max(sc.values())
                tied = [x for x in cand if sc[x] == b]
                if len(tied) < len(cand):
                    cand = tied
        if len(cand) == 1 and not force_forward:
            a = cand[0]
        else:
            p = model_action_probs(m, tok, rec, path, "cuda", aid)
            a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        path.append((a, s))
    return [a for a, _ in path]


# 先跑 10 题对照,快速定位
sub = pool[:10]
print("[cmp] 前 10 题:", flush=True)
for label, fn in [
    ("official(默认, 每步前向)", lambda r, ms: run_gate_rollout(m, tok, r, "cuda", aid, ms)),
    ("official+skip_forward", lambda r, ms: run_gate_rollout(m, tok, r, "cuda", aid, ms, skip_forward=True)),
    ("my(force_forward=True)", lambda r, ms: my_arm(r, ms, True)),
    ("my(force_forward=False)", lambda r, ms: my_arm(r, ms, False)),
]:
    ok = 0
    t0 = time.time()
    for r in sub:
        ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
        acts = fn(r, ms)
        o, _ = eval_actions(r, acts)
        ok += int(o)
    print(f"[cmp] {label:28s} {ok}/{len(sub)}  ({time.time()-t0:.0f}s)", flush=True)

print("[cmp] DONE", flush=True)
