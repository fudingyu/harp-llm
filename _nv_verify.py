# -*- coding: utf-8 -*-
"""核实:深带上"曼哈顿+禁回访"这个 5 行零模型启发式,是否真的打败 v8 模型。

读数(_zero_prior.py): deep manh_novisit 7/50=0.140 vs v8 free 0.08 / proto 0.10。
若为真,含义很重:
  - 深带的主要瓶颈不是"模型不会算距离",而是"模型不会禁回访/不记忆已访问"。
  - 禁回访是纯符号、零训练、零 oracle 的机制 ⇒ 可直接进协议。

但要先排除三个假象:
  1. max_steps 给到 120 是否给了它不公平的预算(v8 评测也是 90/95,接近)
  2. 它是否只靠"长走"碰运气 —— 看 len 与 topt 的关系
  3. 失败模式(dead/suboptimal)分布

同时测一个更强变体 manh_nv2:禁回访 + 并列时用 rollout 打分(零 oracle)。
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env
from harpll.t1_path import verify

BANDS = [("in", "data/pilot_v8/samples.jsonl", "ood_len"),
         ("deep", "data/ood_len3/samples.jsonl", "ood_len3"),
         ("mid", "data/ood_len2/samples.jsonl", "ood_len2")]


def man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def rollout_score(env, s0, max_steps=200):
    s, seen, n = s0, {s0}, 0
    for _ in range(max_steps):
        if env.is_goal(s):
            return (1, n)
        legal = [a for a in env.legal(s) if env.step(s, a) not in seen]
        if not legal:
            return (0, n)
        s = env.step(s, min(legal, key=lambda x: man(env, env.step(s, x))))
        seen.add(s)
        n += 1
    return (0, n)


def run(env, variant, max_steps=200):
    s, seen, path = env.init_state(), set(), []
    seen.add(s)
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        nv = [a for a in legal if env.step(s, a) not in seen]
        pool = nv or legal
        if variant == "nv":
            a = min(pool, key=lambda x: man(env, env.step(s, x)))
        elif variant == "nv_rollout":
            scored = {x: man(env, env.step(s, x)) for x in pool}
            best = min(scored.values())
            tie = [x for x in pool if scored[x] == best]
            if len(tie) > 1:
                sc = {x: rollout_score(env, env.step(s, x)) for x in tie}
                b = max(sc.values())
                tie = [x for x in tie if sc[x] == b]
            a = tie[0]
        else:
            raise ValueError(variant)
        s = env.step(s, a)
        seen.add(s)
        path.append(a)
    return path


for tag, path_, split in BANDS:
    if not os.path.exists(path_):
        print(f"== {tag}: MISSING {path_}")
        continue
    recs = [json.loads(l) for l in open(path_, encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    print(f"== {tag}  n={len(pool)}", flush=True)
    for variant in ("nv", "nv_rollout"):
        ok = 0
        verdicts = collections.Counter()
        over = []
        for r in pool:
            env = T1Env(r["params"])
            acts = run(env, variant)
            v = verify(r["params"], acts)
            good = bool(v["ok"] and v.get("optimal"))
            ok += good
            if good:
                over.append(len(acts) - r["answer"]["optimal_len"])
            else:
                reached = verify(r["params"], acts)["ok"]
                verdicts["subopt" if reached else "dead"] += 1
        print(f"   {variant:12s} {ok}/{len(pool)} = {ok/len(pool):.3f}   "
              f"fail={dict(verdicts)}", flush=True)
        if over:
            print(f"      成功题的超长: med={sorted(over)[len(over)//2]} "
                  f"max={max(over)} (0=恰好最优)", flush=True)
