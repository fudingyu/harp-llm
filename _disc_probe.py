# -*- coding: utf-8 -*-
"""判别力测试:在"长 D 支路(深度>=9)"的状态上,模型能否区分
   (a) D 正当(在最短路上)  vs  (b) D 是陷阱(不在最短路上)

这是本轮最关键的测量:
  若 p(D|正当) ≈ p(D|陷阱),模型没有任何判别信号,只是把 D 整体压低了
  ⇒ 数据配比/密度都不是杠杆,需要表征或脚手架。
  若 p(D|正当) >> p(D|陷阱),模型有部分判别力,只是阈值偏了
  ⇒ 后处理/校准可能就够。

用法(VPS):
  python _disc_probe.py --root out_m50r/R --tag m50r
  python _disc_probe.py --root out_dt/T   --tag dtT
"""
import argparse, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")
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
ap.add_argument("--root", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int, default=20261113)
ap.add_argument("--cond", default="F0")
ap.add_argument("--device", default="cuda")
ap.add_argument("--data", default="data/ood_len3")
ap.add_argument("--split", default="ood_len3")
args = ap.parse_args()

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, args.seed, args.cond, args.device); m.eval()

recs = [json.loads(l) for l in open(args.data + "/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == args.split and r.get("family") == "T1"]

agg = {"legit": [0, 0.0, 0], "bait": [0, 0.0, 0]}   # n, sum pD, argmax D count
by_t = collections.defaultdict(lambda: {"legit": [0, 0.0, 0], "bait": [0, 0.0, 0]})
for r in pool:
    env = T1Env(r["params"]); D = dist_to_goal(env); L = md_len(env)
    s = env.init_state(); path = []
    t = r["template_id"].split("-")[-2]
    for a in r["answer"]["actions"]:
        m0 = manh(env, s)
        md = {x: env.step(s, x) for x in env.legal(s)
              if manh(env, env.step(s, x)) < m0}
        if "D" in md and 1 + L(md["D"]) >= 9:
            kind = "legit" if D.get(md["D"], 10**9) == D[s] - 1 else "bait"
            p = model_action_probs(m, tok, r, path, args.device, aid)
            for bucket in (agg[kind], by_t[t][kind]):
                bucket[0] += 1
                bucket[1] += p["D"]
                bucket[2] += int(max(p, key=lambda x: p[x]) == "D")
        path.append((a, env.step(s, a)))
        s = env.step(s, a)


def fmt(b):
    n, sp, nD = b
    if not n:
        return "n=0"
    return f"n={n:4d}  p(D)={sp/n:.3f}  argmax=D {nD}/{n}={nD/n:.3f}"


print(f"[disc:{args.tag}] 深度>=9 的 D 支路状态")
print(f"  正当(legit) {fmt(agg['legit'])}")
print(f"  陷阱(bait)  {fmt(agg['bait'])}")
if agg["legit"][0] and agg["bait"][0]:
    print(f"  ⇒ 判别差 Δp(D) = "
          f"{agg['legit'][1]/agg['legit'][0] - agg['bait'][1]/agg['bait'][0]:+.3f}")
print("  按模板:")
for t in sorted(by_t):
    print(f"    {t:9s} legit {fmt(by_t[t]['legit'])} | bait {fmt(by_t[t]['bait'])}")

import json as _json
_json.dump({"tag": args.tag, "root": args.root,
            "agg": {k: {"n": v[0], "sum_pD": v[1], "argmaxD": v[2]} for k, v in agg.items()},
            "by_template": {t: {k: {"n": v[0], "sum_pD": v[1], "argmaxD": v[2]}
                                for k, v in d.items()} for t, d in by_t.items()}},
           open(f"out_calib/disc_{args.tag}.json", "w"), ensure_ascii=False, indent=1)
print(f"[disc:{args.tag}] DONE -> out_calib/disc_{args.tag}.json")
