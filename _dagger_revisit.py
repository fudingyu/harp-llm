# -*- coding: utf-8 -*-
"""关键检验:DAgger 在偏离状态上给的 gold 动作,有多少是"回访"(回头)?

为什么这重要:
  gold 轨迹上零回访(_revisit_label.py: 0/1044, 0/2155)。
  ⇒ 若 DAgger 的数据也来自 gold,那它也从不教"回头"。
  ⇒ **DAgger 的失败可能不是"方法错",而是"数据里没有回头样本"。**
  若成立,这是一个真正没试过的方向:构造"必须回头"的训练数据。

做法:模拟模型偏离(按曼哈顿贪心走 1-3 步错),在偏离状态上算 BFS gold 动作,
统计其中"走到已访问状态"的比例。
"""
import json, sys
from collections import deque
sys.path.insert(0, ".")
from harpll.t1_value import T1Env


def bfs_dist(env, s0):
    if env.is_goal(s0):
        return 0
    seen = {s0: 0}
    q = deque([s0])
    while q:
        cur = q.popleft()
        d = seen[cur]
        for a in env.legal(cur):
            nxt = env.step(cur, a)
            if nxt in seen:
                continue
            if env.is_goal(nxt):
                return d + 1
            seen[nxt] = d + 1
            q.append(nxt)
    return None


for tag, ddir, split in [("in", "data/pilot_v8", "ood_len"),
                         ("deep", "data/ood_len3", "ood_len3")]:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    n_state = 0
    n_revisit = 0
    n_norevisit = 0
    for r in pool:
        env = T1Env(r["params"])
        # 沿 gold 走 k 步,在每步状态上模拟"已走过 gold 前缀"
        s = env.init_state()
        seen = {s}
        for a in r["answer"]["actions"][:-1]:
            # 在 s 上:gold 动作是 a(此时 seen 只含 gold 前缀)
            ds = {}
            for x in env.legal(s):
                d = bfs_dist(env, env.step(s, x))
                ds[x] = d if d is not None else 10**6
            best = min(ds.values())
            gold_acts = [x for x in env.legal(s) if ds[x] == best]
            n_state += 1
            # 其中有多少个 gold 动作会走到已访问状态
            rev = [x for x in gold_acts if env.step(s, x) in seen]
            if rev:
                n_revisit += 1
            else:
                n_norevisit += 1
            s = env.step(s, a)
            seen.add(s)
    print(f"== {tag}: {n_state} 个 gold 前缀状态")
    print(f"   存在'回访型 gold 动作'的状态: {n_revisit} = {n_revisit/n_state*100:.1f}%")
    print(f"   全部 gold 动作都是'新格子'的状态: {n_norevisit} = "
          f"{n_norevisit/n_state*100:.1f}%")
    print()
