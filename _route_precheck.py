# -*- coding: utf-8 -*-
"""换路线假说的零训练预检(2026-12-11)。

背景(§53.1):18 道"深陷阱题"里 14 道**存在完全不碰陷阱的最短路**,
而数据集的答案路径偏偏选了会碰陷阱的那条(答案由方向序 U,D,L,R 的 BFS 生成,先往下走)。

问题:如果答案改走"不碰陷阱的最短路",模型还会错吗?
做法:构造这样一条路,把前缀逐步喂给模型(teacher forcing),看每步 argmax 是否与路线一致。
      —— 这测的是"模型在无陷阱路线上的状态上能不能走对",不需要训练。

判读:
  - 逐题沿无陷阱路线走到底都正确(或被吃掉的步很少) ⇒ **杠杆是路线偏好**,不是陷阱识别;
  - 仍然在某个普通岔口出错 ⇒ 那是另一类失败,与陷阱无关。

用法(本地 CPU 或 VPS GPU):
  python _route_precheck.py --root out_s3/_m50root --tag m50 --device cpu
"""
import argparse, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(int(os.environ.get("RP_THREADS", "3")))
from harpll.t1_value import load_model, load_tok, _a_ids, model_action_probs, T1Env


def manh(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def build(env):
    from collections import deque
    s0 = env.init_state()
    seen = {s0}; dq = deque([s0]); legal = {}
    while dq:
        s = dq.popleft()
        legal[s] = [(a, env.step(s, a)) for a in env.legal(s)]
        for a, t in legal[s]:
            if t not in seen:
                seen.add(t); dq.append(t)
    radj = collections.defaultdict(list)
    for s, ts in legal.items():
        for a, t in ts:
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
    return seen, legal, D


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


def trap_junctions(env, D, L, answer_actions):
    s = env.init_state(); out = set()
    for a in answer_actions:
        m0 = manh(env, s)
        md = {x: env.step(s, x) for x in env.legal(s)
              if manh(env, env.step(s, x)) < m0}
        if ("D" in md and D.get(md["D"], 10**9) != D[s] - 1 and "R" in md
                and D.get(md["R"], 10**9) == D[s] - 1 and 1 + L(md["D"]) >= 9):
            out.add(s)
        s = env.step(s, a)
    return out


def safe_path(env, legal, D, J, order=("U", "D", "L", "R")):
    """构造一条"不碰陷阱岔口"的最短路(贪心+可行性检查)。无解返回 None。"""
    s0 = env.init_state()
    # can_avoid[s] = s 出发是否存在避开 J 的最短路
    can = {}
    for s in sorted([x for x in legal if x in D], key=lambda x: D[x]):
        if s in J:
            can[s] = False; continue
        if D[s] == 0:
            can[s] = True; continue
        ok = False
        for a, t in legal[s]:
            if t in J:
                continue
            if D.get(t, -1) == D[s] - 1 and can.get(t, False):
                ok = True; break
        can[s] = ok
    if not can.get(s0, False):
        return None
    s = s0; path = [s0]
    while D[s] != 0:
        nxt = None
        for a in order:
            for aa, t in legal[s]:
                if aa == a and t not in J and D.get(t, -1) == D[s] - 1 and can.get(t, False):
                    nxt = (a, t); break
            if nxt:
                break
        if not nxt:
            return None
        s = nxt[1]; path.append(s)
    return path


ap = argparse.ArgumentParser()
ap.add_argument("--root", default="out_s3/_m50root")
ap.add_argument("--tag", default="m50")
ap.add_argument("--seed", type=int, default=20261113)
ap.add_argument("--cond", default="F0")
ap.add_argument("--device", default="cpu")
ap.add_argument("--data", default="data/ood_len3")
ap.add_argument("--split", default="ood_len3")
args = ap.parse_args()

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, args.seed, args.cond, args.device); m.eval()
print(f"[route:{args.tag}] loaded", flush=True)

recs = [json.loads(l) for l in open(args.data + "/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == args.split
        and r.get("family", r.get("struct_id", {}).get("family")) == "T1"]

rows = []
for r in pool:
    env = T1Env(r["params"])
    seen, legal, D = build(env); L = md_len(env)
    J = trap_junctions(env, D, L, r["answer"]["actions"])
    if not J:
        continue
    sp = safe_path(env, legal, D, J)
    if sp is None:
        continue        # 躲不开的 4 道
    # 沿无陷阱路线 teacher-force 逐步读 argmax
    path = []
    first_bad = None
    nstep = len(sp) - 1
    for i in range(nstep):
        s = sp[i]; nxt = sp[i + 1]
        gold_a = None
        for a, t in legal[s]:
            if t == nxt:
                gold_a = a; break
        p = model_action_probs(m, tok, r, path, args.device, aid)
        pred = max(p, key=lambda x: p[x])
        if pred != gold_a and first_bad is None:
            first_bad = i + 1
        path.append((gold_a, nxt))
    rows.append({"sid": r["sample_id"], "tmpl": r["template_id"].split("-")[-2],
                 "opt": nstep, "first_bad": first_bad,
                 "ok_route": int(first_bad is None)})
    print(f"[route:{args.tag}] {r['sample_id']} {rows[-1]['tmpl']:9s} "
          f"len={nstep:2d} 首次偏离={first_bad}", flush=True)

n = len(rows); ok = sum(x["ok_route"] for x in rows)
print(f"\n[route:{args.tag}] 可绕开的深陷阱题 {n} 道")
print(f"  沿无陷阱路线逐步走完全对: {ok}/{n} = {ok/max(n,1):.3f}")
if n - ok:
    fb = [x["first_bad"] for x in rows if x["first_bad"]]
    print(f"  首次偏离步号: min={min(fb)} med={sorted(fb)[len(fb)//2]} max={max(fb)}")
json.dump(rows, open(f"out_calib/route_{args.tag}.json", "w"), ensure_ascii=False, indent=1)
print(f"[route:{args.tag}] DONE -> out_calib/route_{args.tag}.json")
