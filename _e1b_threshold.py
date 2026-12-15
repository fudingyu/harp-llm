# -*- coding: utf-8 -*-
"""E1b:解出深带深陷阱题所需的"每步诱饵准确率"门槛。

思路(与 §14.4"一步错即不可达"衔接):
  一题若答案路径上有 k 个诱饵岔口(任意深度),而模型每步独立地以概率 p 选对,
  则该题解出概率 ≈ p^k。要让 18 题里有若干道做对,p 必须很高。

本脚本对 18 道深陷阱题统计:
  - 答案路径上的诱饵岔口数 k(分"深 ≥9"与"浅 <9")
  - 加上"必须远离目标"的状态数(非诱饵但同样考判断)
  - 从轨迹反推各模型在这些岔口上的实际通过率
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
    s = env.init_state()
    deep = []; shallow = []; forced = []
    for a in r["answer"]["actions"]:
        m0 = env.manh(s)
        md = {x: env.step(s, x) for x in env.legal(s) if env.manh(env.step(s, x)) < m0}
        if not md:
            forced.append(s)
        else:
            baits = [x for x in md if D.get(md[x], 10**9) != D[s] - 1]
            if baits:
                dep = max(1 + L(md[x]) for x in baits)
                (deep if dep >= 9 else shallow).append(s)
        s = env.step(s, a)
    if deep:
        info[r["sample_id"]] = (r, env, D, deep, shallow, forced)

print(f"深陷阱题 {len(info)} 道\n")
print(f"{'sid':16s} {'深诱饵':>6s} {'浅诱饵':>6s} {'必绕':>5s} {'门槛p(全对)':>11s}")
for sid, (r, env, D, deep, shallow, forced) in sorted(info.items()):
    k = len(deep) + len(shallow) + len(forced)
    need = (1.0 / 18) ** (1.0 / k) if k else 0
    print(f"{sid:16s} {len(deep):>6d} {len(shallow):>6d} {len(forced):>5d} {need:>10.1%}")

tot_k = [len(d) + len(s) + len(f) for _, _, _, d, s, f in info.values()]
print(f"\n每题岔口数 k: min={min(tot_k)} med={sorted(tot_k)[len(tot_k)//2]} max={max(tot_k)}")
print("若 18 题都要解出,每步平均需 ≥%.1f%%" % (100 * (1.0/18) ** (1.0 / (sum(tot_k)/len(tot_k)))))

print("\n各模型在这些岔口上的实际通过率(过 = 在该状态选了 R 或最短路上的动作):")
for tag, label in (("m50r_deep", "M50r"), ("dtC_deep", "C"), ("dtT_deep", "T")):
    tj = json.load(open(os.path.join(REPO, "out_calib", "s12_%s_traj.json" % tag), encoding="utf-8"))
    good = tot = 0
    for sid, (r, env, D, deep, shallow, forced) in info.items():
        states, acts, _ = replay(env, tj[sid]["free"])
        idx = {st: i for i, st in enumerate(states)}
        for s in deep + shallow + forced:
            if s not in idx:
                continue
            i = idx[s]
            if i >= len(acts):
                continue
            tot += 1
            # 该状态的最短路正确动作
            ok = (D.get(states[i + 1], 10**9) == D[s] - 1) if i + 1 < len(states) else False
            good += int(ok)
    print(f"  {label:5s} 到达 {tot:3d} 次,走对 {good:3d} = {good/max(tot,1):.1%}")
