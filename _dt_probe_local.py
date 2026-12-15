# -*- coding: utf-8 -*-
"""深陷阱处的 teacher-forced 判别:模型"到了那里知道该走 R 吗"?

动机(2026-12-11):
  §15 已证:深带 18 道"最短路径过深陷阱"的题,两模型合计只做对 1 道;
  自由生成里"到达深陷阱时选对"是 0/14。
  但自由生成混入了上游错误。用 **gold 前缀 teacher-forcing** 可以直接问:
  在深陷阱状态上,模型给 R 的概率 vs 给 D 的概率。

判读:
  - 若 teacher-forced 准确率也很低(≈0) ⇒ 模型真不知道 ⇒ "提深陷阱密度造题"是正解
  - 若 teacher-forced 很高(≥60%) ⇒ 模型知道 ⇒ 失败在"没走到那里"或上游累积
    ⇒ 造题未必有用,应优先降上游错误

同时报:全部深陷阱状态(不只第一个)的准确率,以及 p(D)-p(R) 的均值。

用法(VPS):
  python _dt_probe.py --root out_m50r/R --tag m50r
"""
import argparse, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from harpll.t1_value import load_model, load_tok, _a_ids, model_action_probs, T1Env


def manh(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def dist_to_goal(env):
    from collections import deque
    s0 = env.init_state()
    seen = {s0}; adj = {s0: []}; dq = deque([s0])
    while dq:
        s = dq.popleft()
        for a in env.legal(s):
            t = env.step(s, a)
            adj[s].append(t)
            if t not in seen:
                seen.add(t); adj[t] = []; dq.append(t)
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


def md_len(env):
    memo = {}
    def L(s):
        if s in memo:
            return memo[s]
        m0 = manh(env, s); best = 0
        for a in env.legal(s):
            t = env.step(s, a)
            if manh(env, t) < m0:
                v = 1 + L(t)
                if v > best:
                    best = v
        memo[s] = best
        return best
    return L


ap = argparse.ArgumentParser()
ap.add_argument("--root", default="out_s3/_m50root")
ap.add_argument("--tag", default="m50r")
ap.add_argument("--seed", type=int, default=20261113)
ap.add_argument("--cond", default="F0")
ap.add_argument("--device", default="cpu")
ap.add_argument("--data", default="data/ood_len3")
ap.add_argument("--split", default="ood_len3")
args = ap.parse_args()

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, args.seed, args.cond, args.device); m.eval()
print(f"[dtprobe:{args.tag}] loaded {args.root}", flush=True)

recs = [json.loads(l) for l in open(args.data + "/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == args.split
        and r.get("family", r.get("struct_id", {}).get("family")) == "T1"]

rows = []
for r in pool:
    env = T1Env(r["params"]); D = dist_to_goal(env); L = md_len(env)
    acts = r["answer"]["actions"]
    s = env.init_state()
    path = []
    states = []
    for a in acts:
        m0 = manh(env, s)
        md = {x: env.step(s, x) for x in env.legal(s)
              if manh(env, env.step(s, x)) < m0}
        if ("D" in md and D.get(md["D"], 10**9) != D[s] - 1 and "R" in md
                and D.get(md["R"], 10**9) == D[s] - 1 and 1 + L(md["D"]) >= 9):
            states.append((len(path), s, a))     # 该决策前的 gold 前缀长度
        path.append((a, env.step(s, a)))
        s = env.step(s, a)
    if not states:
        continue
    for (k, st, gold_act) in states:
        p = model_action_probs(m, tok, r, path[:k], args.device, aid)
        rows.append({"sid": r["sample_id"], "tmpl": r["template_id"].split("-")[-2],
                     "step": k + 1, "gold": gold_act,
                     "pD": p["D"], "pR": p["R"], "pU": p["U"], "pL": p["L"],
                     "argmax": max(p, key=lambda x: p[x]),
                     "first": int(k == states[0][0])})

n = len(rows)
nR = sum(1 for x in rows if x["argmax"] == "R")
n_goldR = sum(1 for x in rows if x["gold"] == "R")
acc_gold = sum(1 for x in rows if x["argmax"] == x["gold"])
print(f"\n[dtprobe:{args.tag}] 深陷阱状态 {n} 个(来自 {len(set(x['sid'] for x in rows))} 题)")
print(f"  argmax=R 的比例        {nR}/{n} = {nR/max(n,1):.3f}")
print(f"  gold 动作就是 R 的      {n_goldR}/{n}")
print(f"  与 gold 一致            {acc_gold}/{n} = {acc_gold/max(n,1):.3f}")
print(f"  平均 p(D) = {sum(x['pD'] for x in rows)/n:.3f}"
      f"   平均 p(R) = {sum(x['pR'] for x in rows)/n:.3f}")
first = [x for x in rows if x["first"]]
nf = len(first)
nfR = sum(1 for x in first if x["argmax"] == "R")
print(f"\n  只看每题第一个深陷阱: {nf} 个,argmax=R 的 {nfR}/{nf} = {nfR/max(nf,1):.3f}")
print(f"    平均 p(D) = {sum(x['pD'] for x in first)/max(nf,1):.3f}"
      f"   平均 p(R) = {sum(x['pR'] for x in first)/max(nf,1):.3f}")
by = collections.defaultdict(lambda: [0, 0])
for x in first:
    by[x["tmpl"]][0] += 1
    by[x["tmpl"]][1] += int(x["argmax"] == "R")
print("    按模板(第一个深陷阱): " + "  ".join(
    f"{t} {v[1]}/{v[0]}" for t, v in sorted(by.items())))

json.dump(rows, open(f"out_calib/dtprobe_{args.tag}.json", "w"), ensure_ascii=False, indent=1)
print(f"[dtprobe:{args.tag}] DONE -> out_calib/dtprobe_{args.tag}.json", flush=True)
