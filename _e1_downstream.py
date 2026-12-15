# -*- coding: utf-8 -*-
"""E1: T 过了陷阱却仍失败的题,死在哪类状态?

口径修正(§54 用词):
  **"偏离"≠"错误"**。在并列处(D 与 R 都在最短路上)选 D 仍是最优路线。
  真正的**错误** = 走到了不在最短路上的状态,即 D[next] != D[state]-1。

本脚本对 T 深带 18 道深陷阱题:
  1. 判定是否"过完了遇到的全部陷阱"(在每个陷阱岔口都选了 R);
  2. 若过完但未做对,找**第一个真正的错误步**,并分类该状态:
     - tie(D/R 都在最短路上)
     - D 是诱饵(D 递减但不在最短路上)
     - 其他(必须在"不降距"的动作里选)
"""
import json, os, sys, collections
HERE = r"C:\MyData\Development\AutoClaw\harp-recheck"
src = open(os.path.join(HERE, "s12_recheck.py"), encoding="utf-8").read().split("\ndef run(")[0]
exec(src)
REPO = r"C:\MyData\Development\ZCode\harp-llm"

recs = [json.loads(l) for l in open(os.path.join(REPO, "data/ood_len3/samples.jsonl"), encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len3" and r.get("family") == "T1"]

rows = []
for tag, label in (("dtT_deep", "T"), ("dtC_deep", "C"), ("m50r_deep", "M50r")):
    tj = json.load(open(os.path.join(REPO, "out_calib", "s12_%s_traj.json" % tag), encoding="utf-8"))
    cnt = collections.Counter()
    detail = []
    for r in pool:
        env = Env(r["params"]); D = distances(env); L = md_len(env)
        s0 = env.init_state()
        # 陷阱岔口（沿答案路径）
        s = s0; J = []
        for a in r["answer"]["actions"]:
            m0 = env.manh(s)
            md = {x: env.step(s, x) for x in env.legal(s) if env.manh(env.step(s, x)) < m0}
            if ("D" in md and D.get(md["D"], 10**9) != D[s] - 1 and "R" in md
                    and D.get(md["R"], 10**9) == D[s] - 1 and 1 + L(md["D"]) >= 9):
                J.append(s)
            s = env.step(s, a)
        if not J:
            continue
        states, acts, _ = replay(env, tj[r["sample_id"]]["free"])
        n = len(states) - 1
        ok = int(env.is_goal(states[-1]) and n == D[s0])
        # 过完所有遇到的陷阱？
        hits = [(i, st) for i, st in enumerate(states) if st in set(J)]
        passed_all = bool(hits) and all(acts[i] == "R" for i, _ in hits)
        # 第一个真正的错误步（离开最短路）
        first_err = None
        for i in range(len(states) - 1):
            if D.get(states[i + 1], 10**9) != D.get(states[i], 10**9) - 1:
                first_err = i
                break
        if ok:
            cnt["做对"] += 1
            continue
        if not passed_all:
            cnt["没过完陷阱"] += 1
            continue
        # 过完但失败
        if first_err is None:
            cnt["过完但步数/终点异常"] += 1
            continue
        st = states[first_err]; nxt = states[first_err + 1]
        m0 = env.manh(st)
        legal = env.legal(st)
        md = {x: env.step(st, x) for x in legal if env.manh(env.step(st, x)) < m0}
        tD = md.get("D")
        tR = md.get("R")
        D_on = (tD is not None and D.get(tD, 10**9) == D[st] - 1)
        R_on = (tR is not None and D.get(tR, 10**9) == D[st] - 1)
        if D_on and R_on:
            kind = "并列(两个都在最短路上)"
        elif tD is not None and not D_on:
            kind = "D 是诱饵"
        elif not md:
            kind = "无可降距动作(必须远离目标)"
        else:
            kind = "其他"
        cnt["过完但下游失败:" + kind] += 1
        detail.append((r["sample_id"], first_err + 1, acts[first_err], kind,
                       round(1 + L(tD), 1) if tD else None,
                       round(1 + L(tR), 1) if tR else None))
    print(f"\n=== {label}  —— 18 道深陷阱题")
    for k, v in cnt.most_common():
        print(f"    {k}: {v}")
    for d in detail:
        print(f"      {d[0]} 第{d[1]}步选了{d[2]}  {d[3]}  depD={d[4]} depR={d[5]}")
