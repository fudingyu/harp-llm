# -*- coding: utf-8 -*-
"""E1c:按"每步判断准确率"重读三臂三带。

定义:
  判断岔口 = 答案路径上,合法动作里存在"不在最短路上的降距动作"(诱饵)
             或根本没有降距动作(必须远离目标)的状态。
  该步"走对" = 模型在该状态选的落点仍在最短路上(D[t]==D[s]-1)。

为什么用这个指标:
  解题数 ≈ p^k(k 中位 20),对 p 极敏感、样本只有 18,功效极低;
  每步准确率有 ~150 个样本,能分辨 4-5pp 的差异。
"""
import json, os, sys, collections
HERE = r"C:\MyData\Development\AutoClaw\harp-recheck"
src = open(os.path.join(HERE, "s12_recheck.py"), encoding="utf-8").read().split("\ndef run(")[0]
exec(src)
REPO = r"C:\MyData\Development\ZCode\harp-llm"

BANDS = (("in", "data/pilot_v8", "ood_len"),
         ("mid", "data/ood_len2", "ood_len2"),
         ("deep", "data/ood_len3", "ood_len3"))

print(f"{'model':6s} {'band':5s} {'岔口数':>6s} {'走对':>6s} {'每步准确率':>10s} {'解题':>8s}")
for model, tags in (("M50r", {"in": "m50r_in", "mid": "m50r_mid", "deep": "m50r_deep"}),
                    ("C", {"in": "dtC_in", "mid": "dtC_mid", "deep": "dtC_deep"}),
                    ("T", {"in": "dtT_in", "mid": "dtT_mid", "deep": "dtT_deep"})):
    for band, ddir, split in BANDS:
        p = os.path.join(REPO, "out_calib", "s12_%s_traj.json" % tags[band])
        if not os.path.isfile(p):
            print(f"{model:6s} {band:5s}   (缺轨迹)")
            continue
        recs = [json.loads(l) for l in open(os.path.join(REPO, ddir, "samples.jsonl"), encoding="utf-8")]
        pool = [r for r in recs if r["split_role"] == split and r.get("family") == "T1"]
        tj = json.load(open(p, encoding="utf-8"))
        good = tot = solved = 0
        for r in pool:
            env = Env(r["params"]); D = distances(env)
            s = env.init_state(); J = []
            for a in r["answer"]["actions"]:
                m0 = env.manh(s)
                md = {x: env.step(s, x) for x in env.legal(s) if env.manh(env.step(s, x)) < m0}
                if (not md) or any(D.get(md[x], 10**9) != D[s] - 1 for x in md):
                    J.append(s)
                s = env.step(s, a)
            states, acts, _ = replay(env, tj[r["sample_id"]]["free"])
            n = len(states) - 1
            solved += int(env.is_goal(states[-1]) and n == D[env.init_state()])
            idx = {st: i for i, st in enumerate(states)}
            for s in J:
                if s not in idx:
                    continue
                i = idx[s]
                if i + 1 >= len(states):
                    continue
                tot += 1
                good += int(D.get(states[i + 1], 10**9) == D[s] - 1)
        print(f"{model:6s} {band:5s} {tot:>6d} {good:>6d} {good/max(tot,1):>9.1%} {solved:>5d}/50")
