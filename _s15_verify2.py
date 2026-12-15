# -*- coding: utf-8 -*-
"""§50 复核 E/F/G:失败形态、深度分桶(统一定义)、首错后距离变化。"""
import json, os, sys, collections

HERE = r"C:\MyData\Development\AutoClaw\harp-recheck"
src = open(os.path.join(HERE, "s12_recheck.py"), encoding="utf-8").read().split("\ndef run(")[0]
exec(src)

REPO = r"C:\MyData\Development\ZCode\harp-llm"
RUNS = (("M50", "in", "data/pilot_v8", "ood_len", "m50_in"),
        ("M50", "deep", "data/ood_len3", "ood_len3", "m50_deep"),
        ("M50r", "in", "data/pilot_v8", "ood_len", "m50r_in"),
        ("M50r", "deep", "data/ood_len3", "ood_len3", "m50r_deep"))


def load(ddir, split, tag):
    recs = [json.loads(l) for l in open(os.path.join(REPO, ddir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split
            and r.get("family", r.get("struct_id", {}).get("family")) == "T1"]
    tj = json.load(open(os.path.join(REPO, "out_calib", "s12_%s_traj.json" % tag), encoding="utf-8"))
    return pool, tj


print("=" * 92)
print("E: 失败形态 —— 有/无回访 × 是否到终点(只 FREE 臂)")
print("=" * 92)
morph = {}
for model, band, ddir, split, tag in RUNS:
    pool, tj = load(ddir, split, tag)
    no_rev = rev = 0
    no_rev_goal = rev_goal = 0
    no_rev_extra = []
    for r in pool:
        env = Env(r["params"]); D = distances(env)
        states, acts, _ = replay(env, tj[r["sample_id"]]["free"])
        n = len(states) - 1
        ok = int(env.is_goal(states[-1]) and n == D[env.init_state()])
        if ok:
            continue
        seen = {states[0]}; rv = 0
        for st in states[1:]:
            if st in seen:
                rv += 1
            seen.add(st)
        goal = env.is_goal(states[-1])
        if rv == 0:
            no_rev += 1; no_rev_goal += int(goal)
            no_rev_extra.append(n - D[env.init_state()])
        else:
            rev += 1; rev_goal += int(goal)
    print(f"[{model} {band}] 失败 {no_rev + rev}:无回访 {no_rev}(到终点 {no_rev_goal}),"
          f" 有回访 {rev}(到终点 {rev_goal})")
    if no_rev_extra:
        print(f"    无回访失败的超出步数分布: {collections.Counter(no_rev_extra)}")
    morph.setdefault(band, {})[model] = (no_rev, no_rev_goal, rev, rev_goal)

print("\n  —— 两模型合并 ——")
for band in ("in", "deep"):
    a = morph[band]["M50"]; b = morph[band]["M50r"]
    print(f"  {band}: 无回访 {a[0]+b[0]}(到终点 {a[1]+b[1]}),"
          f" 有回访 {a[2]+b[2]}(到终点 {a[3]+b[3]})")

print("\n" + "=" * 92)
print("F: 深度分桶(统一定义:gold 路径上 D 是诱饵且 R 正确,桶 = 1+L(D))")
print("=" * 92)
for model, band, ddir, split, tag in RUNS:
    pool, tj = load(ddir, split, tag)
    expo = collections.defaultdict(lambda: [0, 0])
    for r in pool:
        env = Env(r["params"]); D = distances(env); L = md_len(env)
        states, acts, _ = replay(env, tj[r["sample_id"]]["free"])
        fb = first_bad(env, D, states)
        s = env.init_state()
        last = (fb - 1) if fb else (len(states) - 2)
        for i, a in enumerate(r["answer"]["actions"]):
            if i > last:
                break
            m0 = env.manh(s)
            md = {x: env.step(s, x) for x in env.legal(s) if env.manh(env.step(s, x)) < m0}
            if ("D" in md and D[md["D"]] != D[s] - 1 and "R" in md
                    and D[md["R"]] == D[s] - 1):
                d = 1 + L(md["D"])
                b = "1-4" if d <= 4 else ("5-8" if d <= 8 else "9+")
                expo[b][0] += 1
                if fb is not None and i == fb - 1:
                    expo[b][1] += 1
            s = env.step(s, a)
    tot_e = sum(v[0] for v in expo.values()); tot_x = sum(v[1] for v in expo.values())
    parts = " ".join(f"{b}:{expo[b][1]}/{expo[b][0]}" for b in ("1-4", "5-8", "9+"))
    print(f"[{model} {band}] {parts}   合计 {tot_x}/{tot_e} = {tot_x/max(tot_e,1):.3f}")

print("\n" + "=" * 92)
print("G: 首错之后剩余 BFS 距离的变化(是否恰好多 2 步)")
print("=" * 92)
cnt = collections.Counter()
for model, band, ddir, split, tag in RUNS:
    pool, tj = load(ddir, split, tag)
    c = collections.Counter()
    for r in pool:
        env = Env(r["params"]); D = distances(env)
        states, acts, _ = replay(env, tj[r["sample_id"]]["free"])
        fb = first_bad(env, D, states)
        if fb is None:
            continue
        i = fb - 1
        s = states[i]
        t = states[i + 1] if i + 1 < len(states) else env.step(s, acts[i])
        delta = D.get(t, 10 ** 9) - D.get(s, 10 ** 9)
        c[delta] += 1
        cnt[delta] += 1
    print(f"[{model} {band}] D(next)-D(state) 分布: {dict(sorted(c.items()))}")
print(f"  合计: {dict(sorted(cnt.items()))}")
