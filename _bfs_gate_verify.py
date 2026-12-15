# -*- coding: utf-8 -*-
"""决定性验证:BFS 距离贪心是否 100%?

_rel_vs_osc.py 显示深带 60.6% 的步可由 BFS 距离唯一化,剩余 23.8% 是"两边同距"。
若"同距 ⇒ 两边都在最短路上 ⇒ 选哪个都对",则 BFS 贪心 = 100%。

这对"要不要做格式 v2"是决定性的:
  rel 格式把 d 当输入 ⇒ 推理时必须算 d ⇒ 已经有 oracle。
  而有了 oracle,直接用它做门控就是 100%。
  ⇒ 训练模型去"读" d,上限也不过 100%,且要付一次训练 + 带内掉 16pp。
  ⇒ **rel 被 BFS 门控严格支配。**

本脚本验证 BFS 贪心在三带的成功率,并与 P-manh 的宣称(100%)对齐。
"""
import json, os, sys
from collections import deque
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env
from harpll.t1_path import verify

BANDS = [("in", "data/pilot_v8", "ood_len"),
         ("deep", "data/ood_len3", "ood_len3")]


def bfs_dist_map(env, s0):
    """一次 BFS 得全部状态到 goal 的距离(反向不可行,因为动作有向性弱,
    这里直接正向 BFS 从 s0 展开并记录到每个状态的距离,再取目标)。
    简化:直接算 s0 到 goal 的最短距离 + 对每个邻居算,足够用。"""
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


def run_bfs_greedy(env, max_steps=200):
    s = env.init_state()
    path = []
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        ds = {}
        for a in legal:
            d = bfs_dist_map(env, env.step(s, a))
            ds[a] = d if d is not None else 10**6
        a = min(legal, key=lambda x: ds[x])
        s = env.step(s, a)
        path.append(a)
    return path


for tag, ddir, split in BANDS:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    ok = 0
    fail = []
    for r in pool:
        env = T1Env(r["params"])
        acts = run_bfs_greedy(env)
        v = verify(r["params"], acts)
        good = bool(v["ok"] and v.get("optimal"))
        ok += good
        if not good:
            fail.append((r["sample_id"], r["template_id"].split("-")[-2],
                         r["answer"]["optimal_len"], len(acts),
                         v["ok"], v.get("optimal")))
    print(f"== {tag}: BFS 距离贪心 {ok}/{len(pool)} = {ok/len(pool):.3f}")
    if fail:
        print(f"   失败 {len(fail)} 题:")
        for x in fail[:10]:
            print(f"      {x}")
    print()
