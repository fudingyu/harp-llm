# -*- coding: utf-8 -*-
"""§50 独立复核:第二意见 §14 的三处更正 + §15 的全部断言。

全部用他自己的定义(直接 exec 他的 s12_recheck.py 前半段):
  - 深度 L(s) = 从 s 起沿"严格曼哈顿递减"最多还能走几步(取 max,不是贪心)
  - 深陷阱 = D 合法且曼哈顿递减、但 D 不在最短路上;R 合法且曼哈顿递减且在最短路上;
             且 1 + L(D的落点) >= 9
  - 沿 gold 路径逐状态检查

输出 7 组核对:
  A §15.1 表格(深带 18/32 的解题数)—— 我怀疑他表里 M50 的 0 应为 1
  B §15.2 首错是否恰在深陷阱(14/18)
  C §15.3 模板分布
  D §15.4 上限
  E §15.5-2 失败形态(无回访/有回访 × 是否到终点)
  F §15.5-3 深度分桶(四 run 同一定义)
  G §14.4 首错后剩余距离是否恰好多 2 步
"""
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


def deep_bait_steps(env, D, L, rec):
    """沿 gold 路径返回出现深陷阱的步号集合(1-based)。"""
    s = env.init_state()
    out = []
    for i, a in enumerate(rec["answer"]["actions"]):
        m0 = env.manh(s)
        md = {x: env.step(s, x) for x in env.legal(s) if env.manh(env.step(s, x)) < m0}
        if ("D" in md and D[md["D"]] != D[s] - 1 and "R" in md
                and D[md["R"]] == D[s] - 1 and 1 + L(md["D"]) >= 9):
            out.append(i + 1)
        s = env.step(s, a)
    return out


print("=" * 90)
print("A/B/D: 深带深陷阱分组的解题数、首错位置、上限")
print("=" * 90)
summary = {}
for model, band, ddir, split, tag in RUNS:
    pool, tj = load(ddir, split, tag)
    tpl = collections.Counter()
    n_deep = n_deep_ok = 0
    n_no = n_no_ok = 0
    n_at_bait = 0
    n_at_other = 0
    deep_ids, no_ids = [], []
    for r in pool:
        env = Env(r["params"]); D = distances(env); L = md_len(env)
        baits = deep_bait_steps(env, D, L, r)
        states, acts, _ = replay(env, tj[r["sample_id"]]["free"])
        n = len(states) - 1
        ok = int(env.is_goal(states[-1]) and n == D[env.init_state()])
        fb = first_bad(env, D, states)
        t = r["template_id"].split("-")[-2]
        if baits:
            n_deep += 1; n_deep_ok += ok
            deep_ids.append((r["sample_id"], t, len(baits), fb, ok))
            tpl[("deep", t)] += 1
            tpl[("deep", t, "ok")] += ok
            if fb in baits:
                n_at_bait += 1
            else:
                n_at_other += 1
        else:
            n_no += 1; n_no_ok += ok
            no_ids.append((r["sample_id"], fb, ok))
            tpl[("nodeep", t)] += 1
            tpl[("nodeep", t, "ok")] += ok
    print(f"\n[{model} {band}] 过深陷阱 {n_deep} 题,做对 {n_deep_ok};"
          f" 不过 {n_no} 题,做对 {n_no_ok}; 总 {n_deep_ok + n_no_ok}")
    if band == "deep":
        print(f"    其中首错恰在深陷阱 {n_at_bait},首错在别处 {n_at_other}"
              f"(= 18 - 做对 {n_deep_ok})")
        ub_all = (n_no_ok + n_deep) / len(pool)
        ub_fix = (n_no_ok + n_at_bait) / len(pool)
        print(f"    上限:全修 18 题 = {ub_all:.2f};只修首错在陷阱的 = {ub_fix:.2f}")
        # 模板分解
        for t in ("corridor", "rooms", "gate"):
            a = tpl[("deep", t)]; ao = tpl[("deep", t, "ok")]
            b = tpl[("nodeep", t)]; bo = tpl[("nodeep", t, "ok")]
            print(f"    {t:9s} 过深陷阱 {a:2d}(对{ao})  不过 {b:2d}(对{bo})")
        summary.setdefault("deep", {})[model] = deep_ids

print("\n" + "=" * 90)
print("B2: 两模型首错恰在深陷阱的题是否同一批、同一步号")
print("=" * 90)
for model, band, ddir, split, tag in RUNS:
    if band != "deep":
        continue
    pool, tj = load(ddir, split, tag)
    rows = []
    for r in pool:
        env = Env(r["params"]); D = distances(env); L = md_len(env)
        baits = deep_bait_steps(env, D, L, r)
        if not baits:
            continue
        states, acts, _ = replay(env, tj[r["sample_id"]]["free"])
        fb = first_bad(env, D, states)
        if fb in baits:
            rows.append((r["sample_id"], fb))
    print(f"[{model}] 首错在深陷阱 {len(rows)} 题")
    if model == "M50":
        m50 = dict(rows)
    else:
        m50r = dict(rows)
both = set(m50) & set(m50r)
same_step = sum(1 for k in both if m50[k] == m50r[k])
print(f"    两模型共同的题 {len(both)};其中步号也相同 {same_step}")
print(f"    只在 M50: {sorted(set(m50) - set(m50r))}")
print(f"    只在 M50r: {sorted(set(m50r) - set(m50))}")
