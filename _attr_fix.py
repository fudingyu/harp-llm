# -*- coding: utf-8 -*-
"""修正一个归因错误:禁回访到底误删了多少 gold?

此前 `_n1b` 之前的诊断写"禁回访误删 gold 2.9%(带内)/4.3%(深带)",
但那段代码里的 `g` 已经过曼哈顿门控 ⇒ 把门控自身的代价算进了禁回访。

本脚本四层分解(gold 步上):
  L0  legal            : 全部合法动作
  L1  after_manhattan  : 曼哈顿门控后        <- gate_rollout 用的
  L2  after_novisit    : 再叠加禁回访        <- gate_nv 用的
逐层报 gold 是否还在,才能把两笔代价分开。
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env

BANDS = [("in", "data/pilot_v8", "ood_len"),
         ("deep", "data/ood_len3", "ood_len3")]


def man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


for tag, ddir, split in BANDS:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    tot = 0
    kill_man = 0        # 曼哈顿门控剔除 gold
    kill_nv = 0         # 门控没剔、但禁回访剔了(净增量)
    cand1_man = 0       # 门控后唯一
    cand1_nv = 0        # 门控+禁回访后唯一
    for r in pool:
        env = T1Env(r["params"])
        s = env.init_state()
        seen = {s}
        for a in r["answer"]["actions"]:
            legal = env.legal(s)
            tot += 1
            if not env.gate:
                cur = man(env, s)
                m1 = {x: man(env, env.step(s, x)) for x in legal}
                b = min(m1.values())
                g1 = [x for x in legal if m1[x] == b] if b < cur else legal
                cand1_man += (len(g1) == 1)
                if a not in g1:
                    kill_man += 1
                else:
                    # 只在门控保留了 gold 的情况下,看禁回访是否把它删掉
                    nv = [x for x in g1 if env.step(s, x) not in seen]
                    g2 = nv if nv else g1
                    cand1_nv += (len(g2) == 1)
                    if a not in g2:
                        kill_nv += 1
            s = env.step(s, a)
            seen.add(s)
    print(f"== {tag}  gold 步 {tot}")
    print(f"   曼哈顿门控剔除 gold : {kill_man:4d} = {kill_man/tot*100:5.2f}%")
    print(f"   禁回访额外剔除 gold : {kill_nv:4d} = {kill_nv/tot*100:5.2f}%  <-- 净增量")
    print(f"   门控后唯一化        : {cand1_man:4d} = {cand1_man/tot*100:5.1f}%")
    print(f"   门控+禁回访后唯一化 : {cand1_nv:4d} = {cand1_nv/tot*100:5.1f}%")
    print()
