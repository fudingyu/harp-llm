# -*- coding: utf-8 -*-
"""验证第二意见的漏斗:深带 18 道深陷阱题上,各模型
   ①有没有走到陷阱岔口 ②在那里选了 R 吗 ③过完所有遇到的陷阱吗 ④做对了吗

口径:
  陷阱岔口 = gold 路径上的深陷阱状态(与 _trap_avoid.py 一致)。
  "走到"= 自由生成轨迹访问过该状态(轨迹是确定性的贪心解码)。
  "过了"= 在访问到的每个陷阱岔口上都选了 R(即最短路的正确动作)。
"""
import json, os, sys, collections
HERE = r"C:\MyData\Development\AutoClaw\harp-recheck"
src = open(os.path.join(HERE, "s12_recheck.py"), encoding="utf-8").read().split("\ndef run(")[0]
exec(src)
REPO = r"C:\MyData\Development\ZCode\harp-llm"

recs = [json.loads(l) for l in open(os.path.join(REPO, "data/ood_len3/samples.jsonl"), encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len3" and r.get("family") == "T1"]

info = {}
for r in pool:
    env = Env(r["params"]); D = distances(env); L = md_len(env)
    s = env.init_state(); J = []
    for a in r["answer"]["actions"]:
        m0 = env.manh(s)
        md = {x: env.step(s, x) for x in env.legal(s) if env.manh(env.step(s, x)) < m0}
        if ("D" in md and D.get(md["D"], 10**9) != D[s] - 1 and "R" in md
                and D.get(md["R"], 10**9) == D[s] - 1 and 1 + L(md["D"]) >= 9):
            J.append(s)
        s = env.step(s, a)
    if J:
        info[r["sample_id"]] = (r, env, D, set(J))

print(f"深陷阱题 {len(info)} 道\n")
rows = {}
print(f"{'model':6s} {'走到陷阱':>8s} {'过第一个':>8s} {'过全部':>7s} {'做对':>5s}")
for tag, label in (("m50r_deep", "M50r"), ("dtC_deep", "C"), ("dtT_deep", "T")):
    tj = json.load(open(os.path.join(REPO, "out_calib", "s12_%s_traj.json" % tag), encoding="utf-8"))
    reach = passfirst = passall = solved = 0
    for sid, (r, env, D, J) in info.items():
        states, acts, _ = replay(env, tj[sid]["free"])
        k = len(states) - 1
        ok = int(env.is_goal(states[-1]) and k == D[env.init_state()])
        solved += ok
        # 轨迹上访问到的陷阱岔口(按步序)
        hits = [(i, states[i]) for i in range(len(states)) if states[i] in J]
        if hits:
            reach += 1
            # 在命中处的动作
            good = 0
            for i, st in hits:
                a = acts[i] if i < len(acts) else None
                if a == "R":
                    good += 1
            if acts[hits[0][0]] == "R":
                passfirst += 1
            if good == len(hits):
                passall += 1
    print(f"{label:6s} {reach:>8d} {passfirst:>8d} {passall:>7d} {solved:>5d}")
    rows[label] = {"reach": reach, "pass_first": passfirst,
                   "pass_all": passall, "solved": solved}
