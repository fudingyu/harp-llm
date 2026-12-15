# -*- coding: utf-8 -*-
"""读图门禁的 token 预算实测(第二意见 §6 要求"先用 tokenizer 数准")。

测三种"距离表"写法的 token 成本,与现有题面/步骤行对照:
  A 逐格文本:  "d(3,4)=12, d(3,5)=11, ..."
  B 数字网格:  每行一行逗号分隔的数字(不可达格写 #)
  C 只写偏离格(真实距离 != 曼哈顿)的差异表
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoTokenizer
from harpll.t1_value import T1Env
from harpll.o1_cot import STEPS_MARK

HF = os.environ.get("HARP_HF_DIR", r"C:\Users\fdy10\Downloads\LLM\Qwen3.5-0.8B-hf")
tok = AutoTokenizer.from_pretrained(HF)


def dist(env):
    from collections import deque
    s0 = env.init_state()
    seen = {s0}; dq = deque([s0]); adj = collections.defaultdict(list)
    while dq:
        s = dq.popleft()
        for a in env.legal(s):
            t = env.step(s, a)
            adj[s].append(t)
            if t not in seen:
                seen.add(t); dq.append(t)
    radj = collections.defaultdict(list)
    for s, ts in adj.items():
        for t in ts:
            radj[t].append(s)
    D = {}
    dq = deque()
    for s in seen:
        if env.is_goal(s):
            D[s] = 0; dq.append(s)
    while dq:
        t = dq.popleft()
        for s in radj[t]:
            if s not in D:
                D[s] = D[t] + 1; dq.append(s)
    return D


import collections

BANDS = (("in", "data/pilot_v8", "ood_len"),
         ("mid", "data/ood_len2", "ood_len2"),
         ("deep", "data/ood_len3", "ood_len3"))
print(f"{'band':5s} {'hl':>3s} {'wl':>3s} {'可达格':>5s} {'题面tok':>7s} "
      f"{'A逐格':>7s} {'B网格':>7s} {'C差异':>7s} {'步骤行':>7s} {'A合计':>7s} {'B合计':>7s}")
for band, ddir, split in BANDS:
    recs = [json.loads(l) for l in open(os.path.join(ddir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r.get("family") == "T1"]
    agg = collections.defaultdict(list)
    for r in pool[:10]:
        env = T1Env(r["params"]); D = dist(env)
        head = r["views"]["nl"] + STEPS_MARK
        # A 逐格
        cells = sorted([s for s in D if s[2] is False or True])
        A = "各格到终点的真实距离:" + ", ".join(
            f"({s[0]},{s[1]})={D[s]}" for s in sorted(D))
        # B 数字网格(按行,不可达写 #)
        rows = []
        for i in range(env.h):
            row = []
            for j in range(env.w):
                hit = [D[s] for s in D if s[0] == i and s[1] == j]
                row.append(str(hit[0]) if hit else "#")
            rows.append(",".join(row))
        B = "各格到终点的真实距离(按行,不可达为#):" + " / ".join(rows)
        # C 差异表
        diffs = [(s, D[s]) for s in D
                 if D[s] != abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])]
        C = ("与曼哈顿不同的格:" + ", ".join(f"({s[0]},{s[1]})={d}" for s, d in
                                       sorted(diffs))) if diffs else ""
        steps = "".join(f"第{i}步: D, 走后位置=({s[0]},{s[1]})\n"
                        for i, (a, s) in enumerate(
                            [(a, s) for a, s in zip(r["answer"]["actions"], [None]*999)], 1)
                        if s is not None and False)
        nstep = len(r["answer"]["actions"])
        steps_tok = nstep * len(tok("第1步: D, 走后位置=(1,2)\n")["input_ids"])
        agg["reach"].append(len(D))
        agg["h"].append(env.h); agg["w"].append(env.w)
        agg["head"].append(len(tok(head)["input_ids"]))
        agg["A"].append(len(tok(A)["input_ids"]))
        agg["B"].append(len(tok(B)["input_ids"]))
        agg["C"].append(len(tok(C)["input_ids"]))
        agg["steps"].append(steps_tok)
    m = lambda k: int(round(sum(agg[k]) / len(agg[k])))
    print(f"{band:5s} {m('h'):>3d} {m('w'):>3d} {m('reach'):>5d} {m('head'):>7d} "
          f"{m('A'):>7d} {m('B'):>7d} {m('C'):>7d} {m('steps'):>7d} "
          f"{m('head')+m('A')+m('steps'):>7d} {m('head')+m('B')+m('steps'):>7d}")
