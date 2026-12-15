# -*- coding: utf-8 -*-
"""诊断:协议的 rollout 破并列在深带是否还有判别力?

假设:`_rollout_score` 是"novisit 贪心曼哈顿,一旦无法降距就停",返回 (到目标, n)。
在深带(大网格 19x19、障碍稀疏、topt 41-48),贪心降距极易陷入局部极小,
于是所有候选都返回 (0, 小 n) ⇒ **全部并列 ⇒ rollout 提供零信息**。

量三件事:
  A. rollout 打分后仍并列的比例(按 band)
  B. 并列时 n 的分布(若 n 普遍为 0,说明 rollout 一步就卡死)
  C. 替代 rollout(允许横向移动 + 禁回访 + 曼哈顿兜底)的判别力
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env

BANDS = [("in", "data/pilot_v8/samples.jsonl", "ood_len"),
         ("deep", "data/ood_len3/samples.jsonl", "ood_len3")]


def man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def score_v1(env, s0, max_steps=60):
    """现行协议的打分:一停即止。"""
    s, seen, n = s0, {s0}, 0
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
            return (0, n)          # ← 卡死即止,深带里这一步极早触发
        s = env.step(s, min(x for x in legal if ms[x] == m))
        seen.add(s)
        n += 1
    return (0, n)


def score_v3(env, s0, max_steps=200):
    """替代打分:禁回访 + 优先降距,无降距时取横移(仍按曼哈顿最小)。
    不早停 ⇒ 在深带也能走满预算,给出可区分的分数。"""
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


def gate_cand(env, s, legal):
    cand = legal
    if not env.gate:
        cur = man(env, s)
        m1 = {a: man(env, env.step(s, a)) for a in legal}
        best = min(m1.values())
        if best < cur:
            cand = [a for a in legal if m1[a] == best]
    return cand


for tag, path, split in BANDS:
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    n_steps = 0
    tie1 = tie3 = 0
    n0_v1 = collections.Counter()
    n0_v3 = collections.Counter()
    only3 = 0        # v1 并列但 v3 能分开
    for r in pool:
        env = T1Env(r["params"])
        s = env.init_state()
        for a in r["answer"]["actions"]:
            legal = env.legal(s)
            cand = gate_cand(env, s, legal)
            n_steps += 1
            if len(cand) > 1:
                sc1 = {x: score_v1(env, env.step(s, x)) for x in cand}
                b1 = max(sc1.values())
                k1 = [x for x in cand if sc1[x] == b1]
                if len(k1) > 1:
                    tie1 += 1
                    n0_v1[min(v[1] for v in sc1.values())] += 1
                sc3 = {x: score_v3(env, env.step(s, x)) for x in cand}
                b3 = max(sc3.values())
                k3 = [x for x in cand if sc3[x] == b3]
                if len(k3) > 1:
                    tie3 += 1
                    n0_v3[min(v[1] for v in sc3.values())] += 1
                elif len(k1) > 1:
                    only3 += 1
            s = env.step(s, a)
    print(f"== {tag}  gold 步 {n_steps}")
    print(f"   门控后 >1 候选的步: {tie1 + only3 + (0)} (见下)")
    print(f"   v1(现行) rollout 后仍并列: {tie1}  = {tie1/max(n_steps,1)*100:.1f}% of all steps")
    print(f"   v3(不早停) rollout 后仍并列: {tie3}  = {tie3/max(n_steps,1)*100:.1f}% of all steps")
    print(f"   v1 并列但 v3 能分开的步: {only3}")
    print(f"   v1 并列时 n 分布(前6): {dict(sorted(n0_v1.items())[:6])}")
    print(f"   v3 并列时 n 分布(前6): {dict(sorted(n0_v3.items())[:6])}")
    print()
