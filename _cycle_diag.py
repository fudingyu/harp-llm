# -*- coding: utf-8 -*-
"""分解:禁回访的增益到底来自哪一步?

零模型读数(已核实):
  深带 manhattan(允许回退) 0.060 → manh_novisit(禁回访) 0.140
  ⇒ 禁回访在深带带来 +8pp(3/50 → 7/50)

问题:这 +8pp 是"避免了振荡死循环",还是"避免了走错后无法回头"?
做法:逐题对比两条轨迹,找第一个分歧步,看旧策略是否进入了
      2-步或 3-步的循环(A→B→A 或 A→B→C→A)。
      若循环率显著高,则禁回访的价值是"防振荡",可用更轻的机制
      (如"最近 4 步内出现过的状态不再进入")实现。
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env
from harpll.t1_path import verify


def man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def trace(env, ban_visited, max_steps=200):
    s, seen, path, states = env.init_state(), set(), [], [env.init_state()]
    seen.add(s)
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        pool = legal
        if ban_visited:
            nv = [a for a in legal if env.step(s, a) not in seen]
            if nv:
                pool = nv
        a = min(pool, key=lambda x: man(env, env.step(s, x)))
        s = env.step(s, a)
        seen.add(s)
        path.append(a)
        states.append(s)
    return path, states


def cycle_len(states, w=8):
    """返回轨迹中最近 w 个状态里出现重复的最短周期(无则 0)。"""
    if len(states) < 4:
        return 0
    tail = states[-w:]
    for k in (2, 3, 4):
        if len(tail) >= 2 * k and tail[-k:] == tail[-2 * k:-k]:
            return k
    return 0


for tag, ddir, split in [("in", "data/pilot_v8", "ood_len"),
                         ("deep", "data/ood_len3", "ood_len3")]:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    cyc = collections.Counter()
    stat = {"ban_ok": 0, "free_ok": 0, "ban_cycle": 0, "free_cycle": 0,
            "ban_dead": 0, "free_dead": 0}
    for r in pool:
        env = T1Env(r["params"])
        p1, s1 = trace(env, True)
        p2, s2 = trace(env, False)
        v1 = verify(r["params"], p1)
        v2 = verify(r["params"], p2)
        ok1 = bool(v1["ok"] and v1.get("optimal"))
        ok2 = bool(v2["ok"] and v2.get("optimal"))
        stat["ban_ok"] += ok1
        stat["free_ok"] += ok2
        c1, c2 = cycle_len(s1), cycle_len(s2)
        cyc[("ban", c1)] += 1
        cyc[("free", c2)] += 1
        stat["ban_cycle"] += bool(c1)
        stat["free_cycle"] += bool(c2)
        stat["ban_dead"] += (not v1["ok"])
        stat["free_dead"] += (not v2["ok"])
    n = len(pool)
    print(f"== {tag} n={n}")
    print(f"   成功:  禁回访 {stat['ban_ok']}/{n}={stat['ban_ok']/n:.3f}   "
          f"允许回访 {stat['free_ok']}/{n}={stat['free_ok']/n:.3f}")
    print(f"   未到目标: 禁回访 {stat['ban_dead']}   允许回访 {stat['free_dead']}")
    print(f"   轨迹尾部有 2-4 步循环: 禁回访 {stat['ban_cycle']} 题   "
          f"允许回访 {stat['free_cycle']} 题")
    print(f"   循环周期分布(允许回访): "
          f"{ {k[1]: v for k, v in sorted(cyc.items()) if k[0]=='free' and k[1]} }")
    print()
