# -*- coding: utf-8 -*-
"""实验 10a:换表不换模型 —— 沿标签路线 teacher-forced,逐状态落盘。

性质:零训练。用实验 10 的权重,只改题面里的表。
输出:每个状态一行(题号/步号/状态/步型/gold 动作/模型动作/四动作概率/四邻格表值)。
目的:把"表被读"(③)与"读不准"(②)分开 —— 见第二意见 REVIEW-E10 §5。

用法(VPS):
  python _e10_probe_run.py --data data/probe/true --tag e10p_true --device cuda
"""
import argparse, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")
import torch
from harpll.t1_value import load_model, load_tok, _a_ids, model_action_probs, T1Env

HDR = "各格到终点的真实距离(按行,不可达为#):"


def manh(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def dist_to_goal(env):
    from collections import deque
    s0 = env.init_state(); seen = {s0}; dq = deque([s0]); legal = {}
    while dq:
        s = dq.popleft()
        legal[s] = [env.step(s, a) for a in env.legal(s)]
        for t in legal[s]:
            if t not in seen:
                seen.add(t); dq.append(t)
    radj = {}
    for s, ts in legal.items():
        for t in ts:
            radj.setdefault(t, []).append(s)
    D = {}
    dq = deque()
    for s in seen:
        if env.is_goal(s):
            D[s] = 0; dq.append(s)
    while dq:
        t = dq.popleft()
        for s in radj.get(t, []):
            if s not in D:
                D[s] = D[t] + 1; dq.append(s)
    return D


def parse_table(nl):
    if HDR not in nl:
        return {}
    body = nl.split(HDR, 1)[1].strip()
    tab = {}
    for i, row in enumerate(body.split(" / ")):
        for j, c in enumerate(row.split(",")):
            c = c.strip()
            if c.isdigit():
                tab[(i, j)] = int(c)
    return tab


ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--root", default="out_e10/R")
ap.add_argument("--seed", type=int, default=20261113)
ap.add_argument("--cond", default="F0")
ap.add_argument("--device", default="cuda")
args = ap.parse_args()

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, args.seed, args.cond, args.device); m.eval()

recs = [json.loads(l) for l in open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
pool = [r for r in recs if r.get("family", r.get("struct_id", {}).get("family")) == "T1"]
steps = []
for r in pool:
    env = T1Env(r["params"]); D = dist_to_goal(env)
    tab = parse_table(r["views"]["nl"])
    s = env.init_state(); path = []
    for gold_a in r["answer"]["actions"]:
        m0 = manh(env, s)
        legal = env.legal(s)
        md = {x: env.step(s, x) for x in legal if manh(env, env.step(s, x)) < m0}
        kind = "forced" if not md else ("decoy" if any(
            D.get(md[x], 10**9) != D[s] - 1 for x in md) else "normal")
        p = model_action_probs(m, tok, r, path, args.device, aid)
        a_star = max(legal, key=lambda x: p[x])
        tv = {x: tab.get((env.step(s, x)[0], env.step(s, x)[1])) for x in legal}
        steps.append({"sid": r["sample_id"], "split": r.get("split_role"),
                      "tmpl": r["template_id"].split("-")[-2],
                      "t": len(path), "s": list(s), "row": s[0],
                      "kind": kind, "gold": gold_a, "a": a_star,
                      "good": int(D.get(env.step(s, a_star), 10**9) == D[s] - 1),
                      "p": {x: round(float(p[x]), 4) for x in legal},
                      "tv": tv,
                      "d_now": D.get(s), "d_star": D.get(env.step(s, a_star)),
                      "d_gold": D.get(env.step(s, gold_a))})
        path.append((gold_a, env.step(s, gold_a)))
        s = env.step(s, gold_a)

os.makedirs("out_calib", exist_ok=True)
json.dump(steps, open(f"out_calib/probe_{args.tag}.json", "w"), ensure_ascii=False)

by = collections.defaultdict(lambda: [0, 0])
for x in steps:
    by[(x["split"], x["kind"])][0] += 1
    by[(x["split"], x["kind"])][1] += x["good"]
print(f"[probe:{args.tag}] 状态 {len(steps)}")
for k in sorted(by, key=lambda z: (str(z[0]), z[1])):
    n, g = by[k]
    print(f"  {k[0]:10s} {k[1]:7s} {g}/{n} = {g/max(n,1):.3f}")
print(f"[probe:{args.tag}] DONE -> out_calib/probe_{args.tag}.json")
