# -*- coding: utf-8 -*-
"""平局探针:在"D 与 R 都可走且深度对称(depD==depR)"的岔口上,模型的偏好。

背景(2026-12-11):
  S13-DT 治疗臂在深度>=9 处判别近乎完美(legit p(D)=0.94 / bait 0.13),
  但深带走廊非深陷阱 7/10 -> 0/10。逐题看,7 个失败都在
  "depD == depR 且都 < 9"的浅对称岔口上选了 R(而 D 正确)。
  ⇒ 假设:治疗臂把**对称岔口的平局偏好**从 D 翻到了 R,这与深陷阱无关。

分桶:
  A 深且 D 正确(depD>=9, D 在最短路)      —— 预期几乎全选 D
  B 浅对称且 D 正确(depD==depR<9)          —— 平局桶,机制所在
  C 浅不对称且 D 正确(depD!=depR<9)        —— 有深度差可用
报告每桶的 argmax=D 比例与平均 p(D),以及对 D 不正确的对称桶(真正的陷阱)。

用法(VPS):
  python _tie_probe.py --root out_m50r/R --tag m50r
  python _tie_probe.py --root out_dt/T   --tag dtT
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

BUCKETS = ("A_deep_Dcorrect", "B_shallowSym_Dcorrect",
           "C_shallowAsym_Dcorrect", "D_shallowSym_Dbait")
agg = {b: [0, 0.0, 0] for b in BUCKETS}
for r in pool:
    env = T1Env(r["params"]); D = dist_to_goal(env); L = md_len(env)
    s = env.init_state(); path = []
    for a in r["answer"]["actions"]:
        m0 = manh(env, s)
        md = {x: env.step(s, x) for x in env.legal(s)
              if manh(env, env.step(s, x)) < m0}
        if "D" in md and "R" in md:
            dD = 1 + L(md["D"]); dR = 1 + L(md["R"])
            Dcorr = D.get(md["D"], 10**9) == D[s] - 1
            if Dcorr and dD >= 9:
                k = "A_deep_Dcorrect"
            elif Dcorr and dD == dR:
                k = "B_shallowSym_Dcorrect"
            elif Dcorr:
                k = "C_shallowAsym_Dcorrect"
            elif dD == dR:
                k = "D_shallowSym_Dbait"
            else:
                k = None
            if k:
                p = model_action_probs(m, tok, r, path, args.device, aid)
                agg[k][0] += 1; agg[k][1] += p["D"]
                agg[k][2] += int(max(p, key=lambda x: p[x]) == "D")
        path.append((a, env.step(s, a)))
        s = env.step(s, a)

import json as _json
_json.dump({"tag": args.tag, "root": args.root,
            "buckets": {b: {"n": v[0], "sum_pD": v[1], "argmaxD": v[2]} for b, v in agg.items()}},
           open(f"out_calib/tie_{args.tag}.json", "w"), ensure_ascii=False, indent=1)
print(f"[tie:{args.tag}]")
for b in BUCKETS:
    n, sp, nD = agg[b]
    if not n:
        print(f"  {b:24s} n=0"); continue
    print(f"  {b:24s} n={n:4d}  p(D)={sp/n:.3f}  argmax=D {nD}/{n}={nD/n:.3f}")
print(f"[tie:{args.tag}] DONE -> out_calib/tie_{args.tag}.json")
