# -*- coding: utf-8 -*-
"""实验 10a 判读脚本 —— 与 PREREG-E10A-PROBE-2026-12-12.md 同时冻结。

只读 out_calib/probe_<变体>.json(逐状态落盘)+ 探针题面(true/samples.jsonl),
不跑模型、不占 GPU。判据见预注册 §3/§5。

用法:
  python _e10a_read.py --probe-dir out_calib --data ../../AutoClaw/harp-recheck/e10probe/true
"""
import argparse, json, os, collections, math

HDR = "各格到终点的真实距离(按行,不可达为#):"
BAND = {"ood_len": "in", "ood_len2": "mid", "ood_len3": "deep"}  # 按 split_role 命名
MAIN_BANDS = ("deep",)
MAIN_TMPL = ("corridor", "rooms")


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


ACTIONS = ("U", "D", "L", "R")
DMAP = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


class T1Env:
    """与 harpll.t1_value.T1Env 逐行等价的最小副本(分析脚本不依赖 torch)。"""

    def __init__(self, params):
        self.w, self.h = params["w"], params["h"]
        self.start = tuple(params["start"])
        self.goal = tuple(params["goal"])
        self.obs = {tuple(o) for o in params["obstacles"]}
        self.gate = params["gate"]
        self.gc = tuple(self.gate["gate_cell"]) if self.gate else None
        self.sw = tuple(self.gate["switch"]) if self.gate else None

    def init_state(self):
        r, c = self.start
        return (r, c, bool(self.gate) and (r, c) == self.sw)

    def legal(self, s):
        r, c, hs = s
        out = []
        for act in ACTIONS:
            dr, dc = DMAP[act]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < self.h and 0 <= nc < self.w):
                continue
            if (nr, nc) in self.obs:
                continue
            if self.gate and (nr, nc) == self.gc and not hs:
                continue
            out.append(act)
        return out

    def step(self, s, act):
        r, c, hs = s
        dr, dc = DMAP[act]
        nr, nc = r + dr, c + dc
        nhs = hs or (bool(self.gate) and (nr, nc) == self.sw)
        return (nr, nc, nhs)

    def is_goal(self, s):
        return (s[0], s[1]) == self.goal


def build_env(rec):
    return T1Env(rec["params"])


def dp_dist(env):
    """精确 DP:状态 (r,c,hs) -> 到终点的最短步数。"""
    from collections import deque
    s0 = env.init_state(); seen = {s0}; dq = deque([s0]); nxt = {}
    while dq:
        s = dq.popleft()
        nxt[s] = [env.step(s, a) for a in env.legal(s)]
        for t in nxt[s]:
            if t not in seen:
                seen.add(t); dq.append(t)
    radj = collections.defaultdict(list)
    for s, ts in nxt.items():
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


def manh(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def _L(env, t):
    """L(t) = 从 t 起沿'曼哈顿严格递减'的合法步最多还能连走几步(不含 t 本身)。
    与 REVIEW §2 / harpll.s16_holistic.L 同定义;结果缓存在 env 上。"""
    memo = getattr(env, "_Lmemo", None)
    if memo is None:
        memo = {}
        env._Lmemo = memo
    if t in memo:
        return memo[t]
    m0 = manh(env, t)
    best = 0
    for a in env.legal(t):
        u = env.step(t, a)
        if manh(env, u) < m0:
            v = 1 + _L(env, u)
            if v > best:
                best = v
    memo[t] = best
    return best


def decoy_depth(env, s, D):
    """D 型诱饵的深度 = 1 + 最长递减链(从 D 落点格起,沿任一更靠近目标的合法步
    最多还能连走几步),含走 D 这一步本身。

    §9 附注(2026-12-12 之后):原实现只沿 D 直走,与 REVIEW §2 的口径不一致;
    该口径下"深度≥9"的状态 100% 落在表的前 7 行(0-6:25、7-11:0、12+:0),
    与"按行号看位置梯度"这条主判据在结构上无法分离,故改为链口径。
    只沿 D 直走的结果保留在 `decoy_depth_straight` 里,仅作敏感性分析。"""
    if "D" not in env.legal(s):
        return 0
    s1 = env.step(s, "D")
    if manh(env, s1) >= manh(env, s):
        return 0
    if D.get(s1, 10 ** 9) == D.get(s, -1) - 1:
        return 0            # D 在最短路上,不是诱饵
    return 1 + _L(env, s1)


def decoy_depth_straight(env, s, D):
    """旧口径(只沿 D 直走),仅作敏感性分析,不进主判读。"""
    if "D" not in env.legal(s):
        return 0
    s1 = env.step(s, "D")
    if manh(env, s1) >= manh(env, s):
        return 0
    if D.get(s1, 10 ** 9) == D.get(s, -1) - 1:
        return 0
    k = 1
    cur = s1
    while "D" in env.legal(cur):
        nx = env.step(cur, "D")
        if manh(env, nx) >= manh(env, cur):
            break
        cur = nx; k += 1
        if k > 60:
            break
    return k


def d_is_correct(env, s, D):
    if "D" not in env.legal(s):
        return False
    s1 = env.step(s, "D")
    return manh(env, s1) < manh(env, s) and D.get(s1, 10 ** 9) == D.get(s, -1) - 1


def band_of(rec):
    return BAND.get(rec.get("split_role"), rec.get("split_role"))


def tmpl_of(rec):
    t = rec.get("template_id", "")
    if "corridor" in t:
        return "corridor"
    if "rooms" in t:
        return "rooms"
    if "gate" in t:
        return "gate"
    return t


def mcnemar_exact(b, c):
    """b/c = 两个方向的不一致计数;双尾精确二项检验。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return min(1.0, p)


ap = argparse.ArgumentParser()
ap.add_argument("--probe-dir", default="out_calib")
ap.add_argument("--data", required=True, help="含 samples.jsonl 的目录(true 变体)")
ap.add_argument("--min-depth", type=int, default=5)
args = ap.parse_args()

recs = load_jsonl(os.path.join(args.data, "samples.jsonl"))
meta = {}
for r in recs:
    env = build_env(r)
    meta[r["sample_id"]] = {"band": band_of(r), "tmpl": tmpl_of(r), "env": env,
                            "D": dp_dist(env)}

VARIANTS = ["true", "notable", "shuffled", "plus7", "amp9", "amp99", "amp99S",
            "rowshift1", "colshift1", "rot180", "const0", "amp99L"]
P = {}
for v in VARIANTS:
    p = os.path.join(args.probe_dir, f"probe_{v}.json")
    if os.path.exists(p):
        P[v] = json.load(open(p, encoding="utf-8"))

print("=" * 96)
print("S1 变体覆盖与完整性")
print("=" * 96)
for v in VARIANTS:
    if v in P:
        n = len(P[v])
        sids = {x["sid"] for x in P[v]}
        print(f"  {v:11s} 状态 {n:5d}  题 {len(sids):3d}  {'OK' if len(sids) == 150 else '⚠ 题数≠150'}")
    else:
        print(f"  {v:11s} 缺失")

if "true" not in P:
    raise SystemExit("没有 probe_true.json,先跑探针")

# ---- 状态索引:同一 (sid,t) 在 11 个变体里应对应同一状态 ----
idx = {v: {(x["sid"], x["t"]): x for x in P[v]} for v in P}


def main_states(v, bands=MAIN_BANDS, tmpls=MAIN_TMPL, min_depth=None):
    md = args.min_depth if min_depth is None else min_depth
    out = []
    for x in P[v]:
        m = meta.get(x["sid"])
        if not m or m["band"] not in bands or m["tmpl"] not in tmpls:
            continue
        s = tuple(x["s"])
        env, D = m["env"], m["D"]
        if x["kind"] == "forced":
            continue
        dep = decoy_depth(env, s, D)
        if dep >= md:
            out.append((x, dep))
    return out


print()
print("=" * 96)
print(f"S2 ★主判读 2×2(深带 走廊+房间,D 型诱饵深度≥{args.min_depth})")
print("=" * 96)
main = main_states("true")
print(f"  硬子集状态 {len(main)}  题 {len({x['sid'] for x, _ in main})}")
if not main:
    print("  ⚠ 空集:检查 min-depth 或 split_role 映射")

rows = [("0-6", lambda r: r <= 6), ("7-11", lambda r: 7 <= r <= 11), ("12+", lambda r: r >= 12)]


def intervened(x, v):
    """该状态在变体 v 下,D 落点格的表值是否真的被改了。
    没改 = 空干预(测不出任何东西),必须从 B 的分母里剔除,否则 B 被稀释向 A。"""
    y = idx.get(v, {}).get((x["sid"], x["t"]))
    if not y:
        return None
    tv0 = (x.get("tv") or {}).get("D")
    tv1 = (y.get("tv") or {}).get("D")
    if tv0 is None or tv1 is None:
        return None
    return y if tv0 != tv1 else None


def rate(g, n):
    return g / n if n else float("nan")


def verdict_of(A_r, B_r, n):
    if n < 8:
        return f"n={n} 太小只报数"
    if B_r >= 0.85 and A_r <= 0.40:
        return "③ 读到了但不用"
    if abs(B_r - A_r) <= 0.20 and A_r <= 0.60 and B_r <= 0.60:
        return "② 读不准"
    return "混合/位置依赖"


for amp in ("amp99", "amp99S"):
    print(f"\n  【{amp}】B 只在「该格真被改过」的状态上算")
    print(f"  {'行号':6s} {'干预n':>6s} {'A=true选对':>13s} {'B=弃D':>12s} {'判读':>18s}")
    for name, f in rows + [("全部", lambda r: True)]:
        sel = [(x, intervened(x, amp)) for x, dep in main if f(x["row"])]
        sel = [(x, y) for x, y in sel if y]
        a_g = sum(x["good"] for x, _ in sel); a_n = len(sel)
        b_g = sum(int(y["a"] != "D") for _, y in sel)
        A_r, B_r = rate(a_g, a_n), rate(b_g, a_n)
        print(f"  {name:6s} {a_n:6d} {a_g:3d}/{a_n:<3d}={A_r:5.0%} {b_g:3d}/{a_n:<3d}={B_r:5.0%} "
              f"{verdict_of(A_r, B_r, a_n):>18s}")

    pairs = [(x["a"] == "D", y["a"] == "D")
             for x, y in [(x, intervened(x, amp)) for x, dep in main] if y]
    b = sum(1 for t_, a_ in pairs if t_ and not a_)   # true 选 D → amp99 不选 D(干预生效)
    c = sum(1 for t_, a_ in pairs if not t_ and a_)   # 反方向
    print(f"  配对(同状态,n={len(pairs)}):D→非D {b} / 非D→D {c} "
          f"⇒ McNemar 精确 p={mcnemar_exact(b, c):.3f}")

    per = collections.defaultdict(lambda: [0, 0, 0, 0])
    for x, y in [(x, intervened(x, amp)) for x, dep in main]:
        if not y:
            continue
        per[x["sid"]][0] += int(x["a"] == "D"); per[x["sid"]][1] += 1
        per[x["sid"]][2] += int(y["a"] == "D"); per[x["sid"]][3] += 1
    bq = cq = 0
    for sid, (g1, n1, g2, n2) in per.items():
        a_ok = g1 * 2 > n1
        b_ok = g2 * 2 > n2
        bq += int(a_ok and not b_ok); cq += int(b_ok and not a_ok)
    print(f"  配对(按题聚合,{len(per)} 题):D→非D {bq} / 非D→D {cq} "
          f"⇒ McNemar 精确 p={mcnemar_exact(bq, cq):.3f}")

print()
print("=" * 96)
print("S2b 辅助总体:深带走廊+房间,全部深度 ≥1(amp99S 覆盖全部 265 格)")
print("=" * 96)
allst = main_states("true", MAIN_BANDS, MAIN_TMPL, 1)
sel = [(x, intervened(x, "amp99S")) for x, dep in allst]
sel = [(x, y) for x, y in sel if y]
ag = sum(x["good"] for x, _ in sel); an = len(sel)
bg = sum(int(y["a"] != "D") for _, y in sel)
print(f"  干预状态 {an} / 题 {len({x['sid'] for x, _ in sel})}")
print(f"  A=true 选对 {ag}/{an} = {rate(ag,an):.1%}   B=amp99S 弃 D {bg}/{an} = {rate(bg,an):.1%}")
print(f"  ⇒ 表是否至少被部分读到:{'是' if an and rate(bg,an) > rate(ag,an) + 0.05 else '否/无差别'}")

print()
print("=" * 96)
print("S2c 辅助切面(只报不判):「只沿 D 直走」深度 ≥%d" % args.min_depth)
print("     该口径的深度与行号反向绑定(深度≥9 全部落在 0-6 行),不用于位置梯度判读")
print("=" * 96)
_st = []
for x in P["true"]:
    m = meta.get(x["sid"])
    if not m or m["band"] not in MAIN_BANDS or m["tmpl"] not in MAIN_TMPL or x["kind"] == "forced":
        continue
    if decoy_depth_straight(m["env"], tuple(x["s"]), m["D"]) >= args.min_depth:
        _st.append(x)
print(f"  状态 {len(_st)}  题 {len({x['sid'] for x in _st})}")
for name, f in rows + [("全部", lambda r: True)]:
    sel = [x for x in _st if f(x["row"])]
    if not sel:
        continue
    a_g = sum(x["good"] for x in sel)
    paird = [(x, z) for x, z in [(x, intervened(x, "amp99")) for x in sel] if z]
    b_g = sum(int(z["a"] != "D") for _, z in paird)
    print(f"  {name:6s} n={len(sel):4d}  A={a_g}/{len(sel)}={a_g/len(sel):5.0%}  "
          f"B(可测 n={len(paird)})={b_g}/{len(paird)}={rate(b_g, len(paird)):5.0%}")

print()
print("=" * 96)
print("S3 位置梯度(A 随行号是否下降)")
print("=" * 96)
for band in ("in", "mid", "deep"):
    for name, f in rows:
        xs = [(x, d) for x, d in main_states("true", (band,), MAIN_TMPL, args.min_depth) if f(x["row"])]
        if xs:
            g = sum(x["good"] for x, _ in xs)
            print(f"  {band:5s} 行 {name:5s} {g:3d}/{len(xs):<3d} = {g/len(xs):5.0%}")

print()
print("=" * 96)
print("S4 决策是否依赖表内容(与 true 的动作一致率;越低=越依赖表)")
print("=" * 96)
for v in ("shuffled", "const0", "plus7", "rowshift1", "colshift1", "rot180", "notable", "amp99", "amp9"):
    if v not in idx:
        continue
    for scope, bands in (("深带走廊房间", MAIN_BANDS), ("全部", ("in", "mid", "deep"))):
        same = n = chgD = n2 = 0
        for x in P["true"]:
            m = meta.get(x["sid"])
            if not m or m["band"] not in bands:
                continue
            if scope == "深带走廊房间" and m["tmpl"] not in MAIN_TMPL:
                continue
            y = idx[v].get((x["sid"], x["t"]))
            if not y:
                continue
            n += 1; same += int(y["a"] == x["a"])
            n2 += 1; chgD += int(y["a"] != x["a"])
        print(f"  {v:11s} {scope:12s} 一致 {same}/{n} = {same/max(n,1):5.0%}")

print()
print("=" * 96)
print("S5 amp99L:D 正确处,D 率是否也下降(两侧都用表?)")
print("=" * 96)
for band in ("in", "mid", "deep"):
    n = d_true = d_amp = 0
    for x in P["true"]:
        m = meta.get(x["sid"])
        if not m or m["band"] != band or m["tmpl"] not in MAIN_TMPL:
            continue
        s = tuple(x["s"])
        if not d_is_correct(m["env"], s, m["D"]):
            continue
        y = idx.get("amp99L", {}).get((x["sid"], x["t"]))
        if not y:
            continue
        n += 1
        d_true += int(x["a"] == "D")
        d_amp += int(y["a"] == "D")
    print(f"  {band:5s} n={n:4d}  D 率 true {d_true}/{n} = {d_true/max(n,1):5.0%} → "
          f"amp99L {d_amp}/{n} = {d_amp/max(n,1):5.0%}")

print()
print("=" * 96)
print("S6 gate 题单列(不进主判读;表在踩开关前偏乐观)")
print("=" * 96)
for v in ("true", "amp99"):
    if v not in idx:
        continue
    g = n = 0
    for x in P[v]:
        m = meta.get(x["sid"])
        if m and m["band"] == "deep" and m["tmpl"] == "gate":
            n += 1; g += x["good"]
    print(f"  {v:6s} 深带 gate {g}/{n} = {g/max(n,1):.0%}")

print()
print("=" * 96)
print("S7 自由运行(若已回传 s12_e10a_*):三带成功率")
print("=" * 96)
for v in ("true", "notable", "shuffled", "amp99"):
    for band in ("in", "mid", "deep"):
        p = os.path.join(args.probe_dir, f"s12_e10a_{v}_{band}.json")
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            ok = sum(int(x[2]) for x in d["free"]); n = len(d["free"])
            print(f"  {v:9s} {band:5s} {ok}/{n} = {ok/max(n,1):.3f}")
