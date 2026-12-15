# -*- coding: utf-8 -*-
"""造"深陷阱过采样"训练集 + 匹配对照组(纯符号,零模型)。

设计(2026-12-11):
  M50 的训练语料 data/mix_M50 里深陷阱题只占 9.7%(291/3000+),
  而深带评测 ood_len3 占 36%。且两模型在"深陷阱题"上合计只做对 1 道。
  ⇒ 本脚本造两份等量长题,只差深陷阱密度:
     data/dt_treat  1500 题,全部"最短路径经过深陷阱"
     data/dt_ctrl   1500 题,同样长度/网格/模板分布,但深陷阱密度=自然率
  训练时各自并入 mix_M50,得到两臂:
     T 臂密度 ≈ (291+1500)/6659 ≈ 27%
     C 臂密度 ≈ 自然率(预计 8-10%,与 M50 基线相当)

深陷阱定义与第二意见 §15 一致:
  沿 gold 路径存在状态 s:D 合法且曼哈顿递减、D 落点不在最短路上、
  R 合法且曼哈顿递减且在最短路上、且 1+L(D落点) >= 9(L=最多还能递减几步,max)。

用法(VPS):
  python _gen_dt_train.py --n 1500 --seed 20261211
"""
import argparse, json, os, random, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")
from harpll import t1_path
from harpll.gen import build_record
from harpll.t1_value import T1Env

BIG_BUCKETS = {
    "T1-corridor-01": {"grid": [17, 22], "goal_man": [12, 30],
                       "detour": [2, 16], "n_obs": [20, 40], "kmax": 7},
    "T1-rooms-01": {"grid": [16, 22], "goal_man": [12, 30],
                    "detour": [2, 14], "n_obs": [14, 26], "kmax": 5},
    "T1-gate-01": {"grid": [18, 24], "path_len": [30, 50], "n_obs": [2, 8]},
}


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


def deep_hits(rec):
    env = T1Env(rec["params"]); D = dist_to_goal(env); L = md_len(env)
    s = env.init_state(); hits = 0
    for a in rec["answer"]["actions"]:
        m0 = manh(env, s)
        md = {x: env.step(s, x) for x in env.legal(s)
              if manh(env, env.step(s, x)) < m0}
        if ("D" in md and D.get(md["D"], 10**9) != D[s] - 1 and "R" in md
                and D.get(md["R"], 10**9) == D[s] - 1 and 1 + L(md["D"]) >= 9):
            hits += 1
        s = env.step(s, a)
    return hits


ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1500, help="每臂题数")
ap.add_argument("--lo", type=int, default=30)
ap.add_argument("--hi", type=int, default=50)
ap.add_argument("--seed", type=int, default=20261211)
ap.add_argument("--dedup", default="data/pilot_v8,data/ood_len2,data/ood_len3,data/mix_M50")
ap.add_argument("--treat-out", default="data/dt_treat")
ap.add_argument("--ctrl-out", default="data/dt_ctrl")
ap.add_argument("--max-tries", type=int, default=800000)
args = ap.parse_args()

rng = random.Random(args.seed)
used = set()
for d in [x for x in args.dedup.split(",") if x]:
    p = os.path.join(d, "samples.jsonl")
    if not os.path.isfile(p):
        print(f"[gendt] skip missing {p}", flush=True)
        continue
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("family", r.get("struct_id", {}).get("family")) == "T1":
            used.add(("T1", r["struct_id"]["param_hash"]))
print(f"[gendt] dedup keys {len(used)}", flush=True)

# 配额:按深带 18 道深陷阱题的模板构成(corridor 7 / rooms 10 / gate 1)
# 等比放大到 1500。**这是关键设计**——首次尝试按"先到先得"造,
# 结果 gate 占 899/1500,与评测构成完全不符,会使得出的结论无法归因。
QUOTA = {"T1-corridor-01": 0.39, "T1-rooms-01": 0.56, "T1-gate-01": 0.05}
target = {t: int(round(args.n * q)) for t, q in QUOTA.items()}
# 补齐舍入误差
diff = args.n - sum(target.values())
if diff:
    target["T1-rooms-01"] += diff

treat_n = collections.Counter()
ctrl_n = collections.Counter()
treat, ctrl = [], []
deep_pool_rate = [0, 0]
tries = 0
while any(treat_n[t] < target[t] or ctrl_n[t] < target[t] for t in target)         and tries < args.max_tries:
    # 每轮挑"缺口最大"的模板
    cands = [t for t in target if treat_n[t] < target[t] or ctrl_n[t] < target[t]]
    if not cands:
        break
    tid = max(cands, key=lambda t: (target[t] - min(treat_n[t], ctrl_n[t]), t))
    tries += 1
    try:
        out = t1_path.gen(tid, rng, BIG_BUCKETS[tid])
    except Exception:
        continue
    Ln = out["complexity"]["path_len"]
    if Ln is None or not (args.lo <= Ln <= args.hi):
        continue
    h = t1_path.to_structure(tid, out["params"], out["complexity"]).param_hash()
    if ("T1", h) in used:
        continue
    used.add(("T1", h))
    rec = build_record("T1", tid, out, len(treat) + len(ctrl), "plain",
                       "train", rng, meta_extra={"dtgen": True,
                                                 "len_range": [args.lo, args.hi]})
    k = deep_hits(rec) > 0
    deep_pool_rate[0] += 1; deep_pool_rate[1] += int(k)
    if k:
        if treat_n[tid] < target[tid]:
            sid = f"T1-DT-{len(treat):05d}"
            rec["sample_id"] = sid; rec["pair_group"] = sid
            treat.append(rec); treat_n[tid] += 1
    else:
        if ctrl_n[tid] < target[tid]:
            sid = f"T1-DC-{len(ctrl):05d}"
            rec["sample_id"] = sid; rec["pair_group"] = sid
            ctrl.append(rec); ctrl_n[tid] += 1
    if (len(treat) + len(ctrl)) % 300 == 0:
        print(f"[gendt] treat {len(treat)} ctrl {len(ctrl)} (tries={tries},"
              f" 自然深陷阱率={deep_pool_rate[1]/max(deep_pool_rate[0],1):.1%})",
              flush=True)

print(f"[gendt] 配额目标 {target}", flush=True)
print(f"[gendt] 实际 treatment {dict(treat_n)}  control {dict(ctrl_n)}", flush=True)

print(f"[gendt] tries={tries} 生成 {deep_pool_rate[0]} 道 long,"
      f" 其中深陷阱 {deep_pool_rate[1]} = "
      f"{deep_pool_rate[1]/max(deep_pool_rate[0],1):.1%}", flush=True)


def dump(recs, outdir, tag):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "samples.jsonl"), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = sorted(r["complexity"]["path_len"] for r in recs)
    hs = sorted(r["params"]["h"] for r in recs)
    tm = collections.Counter(r["template_id"].split("-")[-2] for r in recs)
    print(f"[gendt] {tag}: {len(recs)} 题 -> {outdir}", flush=True)
    print(f"   path_len min={lens[0]} med={lens[len(lens)//2]} max={lens[-1]}"
          f" | grid_h med={hs[len(hs)//2]} | {dict(tm)}", flush=True)


dump(treat, args.treat_out, "treatment(全深陷阱)")
dump(ctrl, args.ctrl_out, "control(自然率)")
print("[gendt] DONE", flush=True)
