# -*- coding: utf-8 -*-
"""零模型:算三带 gold 路径上"门控后候选数"分布。

回答:E1 只在带内测了协议,深带(ood_len3)的协议杠杆有多大?
若深带 gold 步上门控后候选数远多于带内,协议的均衡效应在深带更弱,
则"数据增益在协议下消失"这个结论不能从带内外推到深带。
"""
import json, statistics, collections
from harpll.t1_value import T1Env
from harpll.t1_path import verify

BANDS = [("in  (ood_len)", "data/pilot_v8", "ood_len"),
         ("mid (ood_len2)", "data/ood_len2", "ood_len2"),
         ("deep(ood_len3)", "data/ood_len3", "ood_len3")]


def man(env, st):
    return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])


def rollout_score(env, s0, max_steps=60):
    s = s0
    seen = {s0}
    n = 0
    for _ in range(max_steps):
        if env.is_goal(s):
            return (1, n)
        legal = [a for a in env.legal(s) if env.step(s, a) not in seen]
        if not legal:
            return (0, n)
        cur = man(env, s)
        ms = {a: man(env, env.step(s, a)) for a in legal}
        m = min(ms.values())
        if m >= cur:
            return (0, n)
        a = min(x for x in legal if ms[x] == m)
        s = env.step(s, a)
        seen.add(s)
        n += 1
    return (0, n)


for name, ddir, split in BANDS:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    c_legal = collections.Counter()
    c_gate = collections.Counter()
    c_roll = collections.Counter()
    by_t = collections.defaultdict(lambda: [0, 0, 0, 0])  # steps, gate1, roll1, gate_gt1_roll1
    for r in pool:
        env = T1Env(r["params"])
        s = env.init_state()
        acts = r["answer"]["actions"]
        for a in acts:
            legal = env.legal(s)
            c_legal[len(legal)] += 1
            cand = legal
            if not env.gate:
                cur = man(env, s)
                m1 = {x: man(env, env.step(s, x)) for x in legal}
                best = min(m1.values())
                if best < cur:
                    cand = [x for x in legal if m1[x] == best]
            c_gate[len(cand)] += 1
            if len(cand) > 1:
                sc = {x: rollout_score(env, env.step(s, x)) for x in cand}
                b = max(sc.values())
                cand = [x for x in cand if sc[x] == b]
            c_roll[len(cand)] += 1
            t = by_t[r["template_id"]]
            t[0] += 1
            t[1] += int(len(c_gate) and False)
            s = env.step(s, a)
    tot = sum(c_legal.values())
    print("==", name, "problems", len(pool), "gold steps", tot)

    def frac(c, k):
        return sum(v for kk, v in c.items() if kk == k) / max(tot, 1)
    print("   legal    mean=%.2f  =1:%.1f%%  >=2:%.1f%%"
          % (sum(k * v for k, v in c_legal.items()) / tot,
             100 * frac(c_legal, 1), 100 * (1 - frac(c_legal, 1))))
    print("   after gate  mean=%.2f  =1:%.1f%%  >=2:%.1f%%"
          % (sum(k * v for k, v in c_gate.items()) / tot,
             100 * frac(c_gate, 1), 100 * (1 - frac(c_gate, 1))))
    print("   after roll  mean=%.2f  =1:%.1f%%  >=2:%.1f%%"
          % (sum(k * v for k, v in c_roll.items()) / tot,
             100 * frac(c_roll, 1), 100 * (1 - frac(c_roll, 1))))
