# -*- coding: utf-8 -*-
"""分离"禁回访阻碍恢复"这个假设。

已确认(_attr_fix.py):禁回访在 **gold 路径上零额外损伤**(0.00% 两带)。
那 gate_nv 带内掉 40pp 只能来自**偏离后的恢复**:
  模型走错进入某状态,禁回访禁止回到之前状态,
  而"原路返回"往往正是唯一的纠正方式。

测法:不跑模型,用一个可控的"偶发选错"智能体。
  每步以概率 p 从门控候选里选错(模拟模型的 q<1),
  然后看两种协议能否把题救回来。
  p=0 时两者应相同;p 增大时,若 gate_nv 掉得更快 ⇒ 假设成立。

四臂:
  gold        : 永远选对(对照,应 100%)
  nv_off/p    : 门控 + rollout 破并列 + 偶发选错(相当于 gate_rollout 的行为)
  nv_on/p     : 门控 + 禁回访 + rollout + 偶发选错(gate_nv)
"""
import json, os, sys, random, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env
from harpll.t1_path import verify

BANDS = [("in", "data/pilot_v8", "ood_len"),
         ("deep", "data/ood_len3", "ood_len3")]
PS = [0.0, 0.05, 0.10, 0.20, 0.35]


def man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def rollout_score(env, s0, max_steps=80, slack=20):
    s, seen, n, idle = s0, {s0}, 0, 0
    for _ in range(max_steps):
        if env.is_goal(s):
            return (1, n)
        legal = [a for a in env.legal(s) if env.step(s, a) not in seen]
        if not legal:
            return (0, n)
        cur = man(env, s)
        best = min(legal, key=lambda x: man(env, env.step(s, x)))
        nxt = env.step(s, best)
        if man(env, nxt) >= cur:
            idle += 1
            if idle > slack:
                return (0, n)
        else:
            idle = 0
        s = nxt
        seen.add(s)
        n += 1
    return (0, n)


def run(env, ban, p_err, rng, max_steps):
    s = env.init_state()
    path, seen = [], {s}
    for _ in range(max_steps):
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
                sc = {x: rollout_score(env, env.step(s, x)) for x in cand}
                bb = max(sc.values())
                tied = [x for x in cand if sc[x] == bb]
                if len(tied) < len(cand):
                    cand = tied
        # 并列时的破并列:随机(等价于"模型概率在并列内随机",不含偏置)
        # 这一步很关键:cand[0] 恒为 U(字母序),会让基线恒为 0,是假象。
        a = rng.choice(cand)
        # 偶发选错:以 p_err 概率无视门控,从全部合法里随机
        if p_err > 0 and rng.random() < p_err:
            a = rng.choice(legal)
        s = env.step(s, a)
        seen.add(s)
        path.append(a)
    return path


def load(ddir, split):
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    return [r for r in recs if r["split_role"] == split and r["family"] == "T1"]


for tag, ddir, split in BANDS:
    pool = load(ddir, split)
    print(f"== {tag} n={len(pool)}")
    print(f"   {'p_err':>6s} {'禁回访关':>9s} {'禁回访开':>9s} {'差':>6s}")
    for p in PS:
        res = {}
        for ban in (False, True):
            rng = random.Random(20261205)
            ok = 0
            for r in pool:
                env = T1Env(r["params"])
                ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
                acts = run(env, ban, p, rng, ms)
                v = verify(r["params"], acts)
                ok += bool(v["ok"] and v.get("optimal"))
            res[ban] = ok
        print(f"   {p:6.2f} {res[False]:>6d}/{len(pool)} {res[True]:>6d}/{len(pool)} "
              f"{res[True]-res[False]:>+6d}")
    print()
