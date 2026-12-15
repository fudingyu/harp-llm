# -*- coding: utf-8 -*-
"""实验 10 的核心诊断:读表执行准确率。

定义(预注册 §3):沿标签路线 teacher-forced,每步取模型 argmax 动作的落点 t,
检查 t 在"真实距离表"里的值是否恰为 d(当前) − 1。
**它测的是"模型有没有按表走",与最终成功率分开报。**

同时报:
  - 条件准确率:只在"该步存在诱饵"(合法动作里有不在最短路上的降距动作)时
  - 分三类:普通步 / 诱饵步 / 必须远离目标的步

用法(VPS):
  python _e10_tbl_exec.py --root out_e10/R --tag e10 --device cuda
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
    seen = {s0}; dq = deque([s0]); adj = collections.defaultdict(list)
    while dq:
        s = dq.popleft()
        for a in env.legal(s):
            t = env.step(s, a)
            adj[s].append(t)
            if t not in seen:
                seen.add(t); dq.append(t)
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


ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int, default=20261113)
ap.add_argument("--cond", default="F0")
ap.add_argument("--device", default="cuda")
ap.add_argument("--bands", default="in:data/pilot_v8_dt:ood_len,mid:data/ood_len2_dt:ood_len2,deep:data/ood_len3_dt:ood_len3")
args = ap.parse_args()

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, args.seed, args.cond, args.device); m.eval()
print(f"[tblexec:{args.tag}] loaded", flush=True)

out = {}
for spec in args.bands.split(","):
    band, ddir, split = spec.split(":")
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split
            and r.get("family", r.get("struct_id", {}).get("family")) == "T1"]
    cnt = collections.Counter()
    for r in pool:
        env = T1Env(r["params"]); D = dist_to_goal(env)
        s = env.init_state(); path = []
        for a in r["answer"]["actions"]:
            m0 = manh(env, s)
            legal = env.legal(s)
            md = {x: env.step(s, x) for x in legal if manh(env, env.step(s, x)) < m0}
            kind = "normal"
            if not md:
                kind = "forced"
            elif any(D.get(md[x], 10**9) != D[s] - 1 for x in md):
                kind = "decoy"
            p = model_action_probs(m, tok, r, path, args.device, aid)
            a_star = max(legal, key=lambda x: p[x])
            t = env.step(s, a_star)
            good = int(D.get(t, 10**9) == D[s] - 1)
            cnt["all_n"] += 1; cnt["all_ok"] += good
            cnt[kind + "_n"] += 1; cnt[kind + "_ok"] += good
            path.append((a, env.step(s, a)))
            s = env.step(s, a)
    out[band] = dict(cnt)
    n = cnt["all_n"]; ok = cnt["all_ok"]
    line = (f"[tblexec:{args.tag}] {band:5s} 读表执行 {ok}/{n} = {ok/max(n,1):.3f}  "
            f"| decoy {cnt['decoy_ok']}/{cnt['decoy_n']} = "
            f"{cnt['decoy_ok']/max(cnt['decoy_n'],1):.3f}  "
            f"| forced {cnt['forced_ok']}/{cnt['forced_n']}  "
            f"| normal {cnt['normal_ok']}/{cnt['normal_n']}")
    print(line, flush=True)

json.dump(out, open(f"out_calib/tblexec_{args.tag}.json", "w"), ensure_ascii=False, indent=1)
print(f"[tblexec:{args.tag}] DONE -> out_calib/tblexec_{args.tag}.json")
