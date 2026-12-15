# -*- coding: utf-8 -*-
"""复核第二意见 REVIEW-E10 的关键数:
  A) 按诱饵深度分层,D 型诱饵处"走对"的比例(三臂对比)—— 检验"表零增量"
  B) gate 题的表是否与真实距离矛盾(检验它的 §3.5 设计缺陷)
  C) E10 深带首错的方向×行号分布(检验"新增浅 U/R 错误")

口径:只用模型自己的最优前缀(第一个真正错误之前)。
"真正错误" = D[next] != D[state]-1(离开最短路)。
"""
import json, os, sys, collections
HERE = r"C:\MyData\Development\AutoClaw\harp-recheck"
src = open(os.path.join(HERE, "s12_recheck.py"), encoding="utf-8").read().split("\ndef run(")[0]
exec(src)
REPO = r"C:\MyData\Development\ZCode\harp-llm"

BANDS = (("in", "data/pilot_v8", "ood_len", {"M50": "m50_in", "M50r": "m50r_in", "E10": "e10_in"}),
         ("mid", "data/ood_len2", "ood_len2", {"M50": None, "M50r": "m50r_mid", "E10": "e10_mid"}),
         ("deep", "data/ood_len3", "ood_len3", {"M50": "m50_deep", "M50r": "m50r_deep", "E10": "e10_deep"}))

print("=" * 96)
print("A) D 型诱饵处走对率(按诱饵深度分层;模型自己的最优前缀上)")
print("=" * 96)
summary = {}
for band, ddir, split, tags in BANDS:
    recs = [json.loads(l) for l in open(os.path.join(REPO, ddir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r.get("family") == "T1"]
    for arm, tag in tags.items():
        if not tag:
            continue
        p = os.path.join(REPO, "out_calib", "s12_%s_traj.json" % tag)
        if not os.path.isfile(p):
            continue
        tj = json.load(open(p, encoding="utf-8"))
        buckets = collections.defaultdict(lambda: [0, 0])
        rows_hist = collections.defaultdict(lambda: [0, 0])
        for r in pool:
            env = Env(r["params"]); D = distances(env); L = md_len(env)
            states, acts, _ = replay(env, tj[r["sample_id"]]["free"])
            # 最优前缀长度
            good_until = len(states) - 1
            for i in range(len(states) - 1):
                if D.get(states[i + 1], 10**9) != D.get(states[i], 10**9) - 1:
                    good_until = i
                    break
            for i, s in enumerate(states):
                if i > good_until:
                    break
                m0 = env.manh(s)
                md = {x: env.step(s, x) for x in env.legal(s) if env.manh(env.step(s, x)) < m0}
                if "D" not in md:
                    continue
                tD = md["D"]
                if D.get(tD, 10**9) == D[s] - 1:
                    continue          # 不是诱饵
                depth = 1 + L(tD)
                b = "1-4" if depth <= 4 else ("5-8" if depth <= 8 else "9+")
                nxt = states[i + 1] if i + 1 < len(states) else None
                ok = int(nxt is not None and D.get(nxt, 10**9) == D[s] - 1)
                buckets[b][0] += 1; buckets[b][1] += ok
                rk = ("0-6" if s[0] <= 6 else ("7-11" if s[0] <= 11 else "12+"))
                rows_hist[rk][0] += 1; rows_hist[rk][1] += ok
        s = f"[{band:4s} {arm:4s}] "
        for b in ("1-4", "5-8", "9+"):
            n, k = buckets[b]
            s += f"{b}: {k}/{n}={k/max(n,1):.0%}  "
        print(s)
        summary[(band, arm)] = dict(buckets)

print("\n  深带 D 型深度≥9 的状态按决策格行号:")
for arm in ("M50", "M50r", "E10"):
    print(f"    {arm:4s} " + "  ".join(f"{k}:{v[1]}/{v[0]}" for k, v in sorted(summary.get(("deep", arm), {}).items())) if False else "", end="")
print()
for band, ddir, split, tags in BANDS:
    if band != "deep":
        continue
    recs = [json.loads(l) for l in open(os.path.join(REPO, ddir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r.get("family") == "T1"]
    for arm, tag in tags.items():
        if not tag:
            continue
        tj = json.load(open(os.path.join(REPO, "out_calib", "s12_%s_traj.json" % tag), encoding="utf-8"))
        rh = collections.defaultdict(lambda: [0, 0])
        for r in pool:
            env = Env(r["params"]); D = distances(env); L = md_len(env)
            states, acts, _ = replay(env, tj[r["sample_id"]]["free"])
            gu = len(states) - 1
            for i in range(len(states) - 1):
                if D.get(states[i + 1], 10**9) != D.get(states[i], 10**9) - 1:
                    gu = i; break
            for i, s in enumerate(states):
                if i > gu:
                    break
                m0 = env.manh(s)
                md = {x: env.step(s, x) for x in env.legal(s) if env.manh(env.step(s, x)) < m0}
                if "D" not in md:
                    continue
                tD = md["D"]
                if D.get(tD, 10**9) == D[s] - 1:
                    continue
                if 1 + L(tD) < 9:
                    continue
                nxt = states[i + 1] if i + 1 < len(states) else None
                ok = int(nxt is not None and D.get(nxt, 10**9) == D[s] - 1)
                rk = ("0-6" if s[0] <= 6 else ("7-11" if s[0] <= 11 else "12+"))
                rh[rk][0] += 1; rh[rk][1] += ok
        print(f"    {arm:4s} " + "  ".join(f"行{k}: {v[1]}/{v[0]}" for k, v in sorted(rh.items())))

print("\n" + "=" * 96)
print("B) gate 题的表与真实距离是否矛盾(检验 §3.5)")
print("=" * 96)
for band, ddir, split, tags in BANDS:
    recs = [json.loads(l) for l in open(os.path.join(REPO, ddir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r.get("family") == "T1"]
    bad = tot = 0
    for r in pool:
        if not r["params"].get("gate"):
            continue
        env = Env(r["params"]); D = distances(env)
        s = env.init_state()
        # 解析表:views.nl 最后一行之后
        nl = r["views"]["nl"]
        tab = {}
        if "不可达为#" in nl:
            body = nl.split("不可达为#):", 1)[1].strip()
            for i, row in enumerate(body.split(" / ")):
                for j, cell in enumerate(row.split(",")):
                    if cell.strip().isdigit():
                        tab[(i, j)] = int(cell)
        for a in r["answer"]["actions"]:
            nxt = env.step(s, a)
            if nxt in D and s in tab and nxt in tab:
                tot += 1
                if tab[nxt] != D[nxt]:
                    bad += 1
            s = nxt
    print(f"  {band:4s} gate 题:标签落点上 表值≠真实距离 {bad}/{tot} = {bad/max(tot,1):.1%}")
