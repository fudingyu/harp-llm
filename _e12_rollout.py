# -*- coding: utf-8 -*-
"""E12:强制读出的 rollout 验证(零训练,只改每步的选择规则)。

规则(--rule):
  none  : argmax p(基线)
  r     : 若 r = 1−corr²(log p, −tv) > tau 且 tv 的 argmin 唯一 ⇒ 选 argmin
  gap   : 若 tv(选中) − min tv ≥ gap 且 argmin 唯一 ⇒ 选 argmin
  beta  : 给 tv 的 argmin 动作加 beta 的 logit 偏置后 argmax

gate 题默认**不覆盖**(gate 表在踩开关前偏乐观);`--override-gate` 可开,用于复核净亏。

逐状态落盘(便于事后换规则重放,不必重跑):
  {"free":[[sid,steps,ok],...],
   "rows":[[sid,band,tmpl,j,state,chosen,gold_bfs_ok,r,tv_json,overridden],...]}

用法(VPS):
  python _e12_rollout.py --root out_e10/R --tag r04 --rule r --tau 0.4 --device cuda
本地自检(零 GPU):
  python _e12_rollout.py --selftest out_calib/probe_true.json data/ood_len3
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HDR = "各格到终点的真实距离(按行,不可达为#):"
BANDS = (("in", "data/pilot_v8", "ood_len"),
         ("mid", "data/ood_len2", "ood_len2"),
         ("deep", "data/ood_len3", "ood_len3"))
MAX_STEPS = 120


# ---------- 规则(纯函数,可在本地自检) ----------
def _corr(a, b):
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 0 or vb <= 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def tv_r(p, tv):
    """tv 不可解释方差:1 − corr²(log p, −tv)。退化返回 None。"""
    acts = [a for a in tv if tv.get(a) is not None and a in p]
    if len(acts) < 3 or len({tv[a] for a in acts}) < 2:
        return None
    z = [math.log(max(p[a], 1e-12)) for a in acts]
    v = [-tv[a] for a in acts]
    c = _corr(z, v)
    return None if c is None else 1.0 - c * c


def decide(p, tv, rule="none", tau=0.4, gap=2, beta=3.0, legal=None, tie="model"):
    """返回 (chosen_action, overridden, r)。p: {a: prob};tv: {a: value|None}

    legal 必须给:model_action_probs 返回的是**四个动作**的概率(含不合法动作),
    只按 p 取 argmax 会选中撞墙动作。"""
    acts = list(legal) if legal else list(p)
    base = max(acts, key=lambda a: p[a])
    tvv = {a: v for a, v in tv.items() if v is not None and a in p}
    r = tv_r(p, tvv)
    if rule == "none" or len(tvv) < 2:
        # 注意:决策只需 >=2 个表值;r 需要 >=3 点才能算相关(tv_r 内部自己判)
        return base, False, r
    if rule == "beta":
        m = min(tvv.values())
        sc = {a: math.log(max(p[a], 1e-12)) + (beta if tvv.get(a) == m else 0.0) for a in acts}
        ch = max(sc, key=lambda a: sc[a])
        return ch, ch != base, r
    m = min(tvv.values())
    cand = [a for a, v in tvv.items() if v == m]
    if len(cand) > 1 and tie == "model" and rule == "gap":
        # 并列 argmin:表说"这些都一样好",按模型概率挑一个(不弃权)
        ch = max(cand, key=lambda a: p[a])
        return ch, ch != base, r
    if len(cand) != 1:
        return base, False, r
    if rule == "r":
        fire = (r is not None and r > tau)
    elif rule == "gap":
        fire = (tvv.get(base) is not None and tvv[base] - m >= gap)
    else:
        raise SystemExit(f"未知规则 {rule}")
    return (cand[0] if len(cand) == 1 else max(cand, key=lambda a: p[a]), True, r) if fire         else (base, False, r)


def decide_s(p, tv, rule, legal, beta=1.0, conf=0.9):
    """第二意见 §5.1 的 S2/S3/S4(模型参与更多的三个臂)。返回 (chosen, overridden, None)"""
    acts = list(legal)
    base = max(acts, key=lambda a: p[a])
    tvv = {a: v for a, v in tv.items() if v is not None and a in acts}
    if len(tvv) < 2:
        return base, False, None
    m = min(tvv.values())
    cand = [a for a, v in tvv.items() if v == m]
    best = max(cand, key=lambda a: p[a])          # 并列按模型概率挑
    if rule == "s2":
        # 只在"模型选了 D 且 D 不在最优集"时介入
        d_off = (base == "D" and tvv.get("D") is not None and tvv["D"] != m)
        return (best, True, None) if d_off else (base, False, None)
    if rule == "s3":
        # 软融合:log p − β·(tv − m)
        sc = {a: math.log(max(p[a], 1e-12)) - beta * (tvv[a] - m) for a in tvv}
        ch = max(sc, key=lambda a: sc[a])
        return ch, ch != base, None
    if rule == "s4":
        # 只在模型不确定(最大概率 < conf)时查表
        if max(p[a] for a in acts) < conf:
            return best, best != base, None
        return base, False, None
    raise SystemExit(f"未知规则 {rule}")


def stats(rows):
    """a=P(错|前对), b=P(错|前错), 错误段均值。err = 该步落点不在最短路上。"""
    ee = eo = oe = oo = 0
    runs = []
    cur = 0
    for band in {x[1] for x in rows}:
        bysid = defaultdict(list)
        for x in rows:
            if x[1] == band:
                bysid[x[0]].append(x)
        for sid, xs in bysid.items():
            xs.sort(key=lambda z: z[3])
            e = [1 - x[6] for x in xs]
            cur = 0
            for v in e:
                if v:
                    cur += 1
                else:
                    if cur:
                        runs.append(cur)
                    cur = 0
            if cur:
                runs.append(cur)
            for i in range(1, len(e)):
                if e[i - 1] and e[i]:
                    ee += 1
                elif e[i - 1]:
                    eo += 1
                elif e[i]:
                    oe += 1
                else:
                    oo += 1
    a = oe / (oe + oo) if (oe + oo) else float("nan")
    b = ee / (ee + eo) if (ee + eo) else float("nan")
    return {"a": a, "b": b, "run_mean": (sum(runs) / len(runs)) if runs else 0.0,
            "run_max": max(runs) if runs else 0}


def selftest(probe_path, deep_dir):
    """用 probe_true.json 的逐状态 dump 验证 decide() 与 r:逐题 teacher-forced 精确匹配。"""
    TL = json.load(open(probe_path, encoding="utf-8"))
    signed = {}
    for x in TL:
        signed[(x["sid"], x["t"])] = x
    rules = [("none", dict()), ("r", dict(tau=0.4)), ("gap", dict(gap=2)), ("beta", dict(beta=3.0))]
    for rule, kw in rules:
        byp = defaultdict(list)
        for (sid, t), x in signed.items():
            if x["split"] != "ood_len3":
                continue
            ch, ov, r = decide(x["p"], x.get("tv") or {}, rule, legal=list(x["p"]), **kw)
            byp[sid].append((t, ch == x["gold"], r))
        ok = sum(1 for sid, xs in byp.items() if all(g for _, g, _ in xs))
        rs = [r for xs in byp.values() for _, _, r in xs if r is not None]
        print(f"  {rule:5s} {kw}  深带全程不改动作 {ok}/{len(byp)}   r 均值 {sum(rs)/max(len(rs),1):.3f}")
    print("  (对照:此前算过的 none 13/50、gap≥2 19、β=3 22、r>τ 20 —— 数值应一致)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out_e10/R")
    ap.add_argument("--tag", default="e12")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rule", default="none",
                    choices=["none", "r", "gap", "beta", "s2", "s3", "s4"])
    ap.add_argument("--conf", type=float, default=0.9, help="S4:最大概率低于它才查表")
    ap.add_argument("--tv-source", default="prompt", choices=["prompt", "live"],
                    help="prompt=用题面里的表(模型看到的);live=每步现算精确距离(纯 oracle 上界,含 gate)")
    ap.add_argument("--tau", type=float, default=0.4)
    ap.add_argument("--gap", type=int, default=2)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--override-gate", action="store_true")
    ap.add_argument("--head", default="", help="学出来的线性头 ckpt;空=用 LM 头")
    ap.add_argument("--head-mode", default="", choices=["", "cls", "reg"],
                    help="cls=分数越大越好;reg=预测 ΔD,越小越好。留空则读 ckpt 里的 mode")
    ap.add_argument("--head-hidden", default="last", choices=["last", "pre"],
                    help="last=旧口径(题面+'第k步: '含尾空格后 h[-1]);"
                         "pre=E20 口径(题面+'第k步:' 无尾空格 → h[-1] 即训练 pred_pos)")
    ap.add_argument("--lm-hidden", default="last", choices=["last", "pre"],
                    help="LM 头读出头位置: last=旧口径(题面+'第k步: '含尾空格后 h[-1],"
                         "E12/E16–E20-LM 全部历史读数);pre=对齐口径(题面+'第k步:' 无尾空格,"
                         "与训练 pred_pos 逐 token 一致)")
    ap.add_argument("--tie-break", default="model", choices=["model", "abstain"],
                    help="并列 argmin 时:model=按模型概率挑(默认);abstain=弃权(旧行为)")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--bands", default="in,mid,deep")
    ap.add_argument("--view", default="nl",
                    help="题面视角(如 nl_grid2d);缺失时 state_text 回退 nl")
    ap.add_argument("--data-dir", default="",
                    help="覆盖数据目录(如 data/probe/true,E10 带表题面)")
    ap.add_argument("--out-dir", default="out_calib")
    ap.add_argument("--full-ckpt", action="store_true",
                    help="加载全参微调整模型权重(<cond>_full.pt, E23);默认加载 LoRA")
    ap.add_argument("--selftest", nargs=2, metavar=("PROBE", "DEEPDIR"))
    args = ap.parse_args()

    if args.selftest:
        selftest(args.selftest[0], args.selftest[1])
        return

    import torch
    from harpll.t1_value import (T1Env, _a_ids, load_full_model, load_model, load_tok,
                                 model_action_probs, state_text)

    head = None
    if args.head:
        ck = torch.load(args.head, map_location="cpu")
        head = torch.nn.Linear(int(ck["dim"]), 4)
        head.load_state_dict(ck["state_dict"]); head.eval().to(args.device)
        if ck.get("mu") is not None and ck.get("std") is not None:
            hmu = ck["mu"].to(args.device).flatten()
            hsd = ck["std"].to(args.device).flatten().clamp(min=1e-4)
        else:
            hmu = hsd = None    # E20: 训练直接吃 h.float(), 无标准化; 评测跳过
        head_mode = args.head_mode or ck.get("mode", "cls")
        print(f"[e12:{args.tag}] 用头 {args.head} mode={head_mode} "
              f"hidden={args.head_hidden} norm={'yes' if hmu is not None else 'no'}",
              flush=True)

    def head_probs(rec, path, aid):
        if args.head_hidden == "pre":
            # 不补尾空格: 文本 = 训练前缀逐 token 一致 (最后一个 token 是 ':')
            text = state_text(rec, path, view=args.view) + f"第{len(path) + 1}步:"
        else:
            text = state_text(rec, path, view=args.view) + f"第{len(path) + 1}步: "
        ids = tok(text)["input_ids"]
        with torch.no_grad():
            h = m.model(input_ids=torch.tensor([ids], device=args.device)
                        ).last_hidden_state[0, -1].float()
        hh = h.flatten()
        if hmu is not None:
            hh = (hh - hmu) / hsd
        sc = head(hh)
        if head_mode == "reg":
            sc = -sc            # 回归头预测 ΔD:越小越好 ⇒ 取负后越大越好
        p = torch.softmax(sc, -1).tolist()
        # 头的 4 个输出槽位顺序 = ACT(U,D,L,R);aid 是 token id,不能用来索引
        return {a: p[i] for i, a in enumerate(("U", "D", "L", "R"))}

    def parse_table(nl):
        if HDR not in nl:
            return {}
        body = nl.split(HDR, 1)[1].strip()
        tab = {}
        for i, row in enumerate(body.split(" / ")):
            for j, c in enumerate(row.split(",")):
                c = c.replace("\xa0", "").strip()
                if c.isdigit():
                    tab[(i, j)] = int(c)
        return tab

    tok = load_tok()
    aid = _a_ids(tok)
    if args.full_ckpt:
        m = load_full_model(args.root, args.seed, args.cond, args.device)
        print(f"[e12:{args.tag}] loaded FULL-FT weights from {args.root}", flush=True)
    else:
        m = load_model(args.root, args.seed, args.cond, args.device)
    m.eval()
    want = set(args.bands.split(","))
    os.makedirs(args.out_dir, exist_ok=True)

    for name, ddir, split in BANDS:
        if name not in want:
            continue
        ddir = args.data_dir or ddir
        with open(os.path.join(ddir, "samples.jsonl"), encoding="utf-8") as f:
            recs = [json.loads(l) for l in f]
        pool = [r for r in recs if r.get("split_role") == split and r.get("family") == "T1"][:args.limit]
        # 防 view 透传丢失(2026-12-15 实际踩到:签名接了 view 但内部漏传,训练用 2D 而评测读 1D)
        if args.view and args.view != "nl" and pool:
            miss = [r.get("sample_id") for r in pool if args.view not in (r.get("views") or {})]
            if miss:
                raise RuntimeError(f"--view {args.view} missing in {len(miss)}/{len(pool)} samples (first: {miss[0]})")
            want_head = pool[0]["views"][args.view]
            got = state_text(pool[0], [], view=args.view).split("步骤：")[0].rstrip("\n")
            if got != want_head:
                raise RuntimeError("view not effective: head mismatch (check state_text plumbing)")
            print(f"[e12:{args.tag}] view={args.view} OK ({len(pool)} samples verified)", flush=True)
        free, rows = [], []
        n_ov = 0
        for r in pool:
            env = T1Env(r["params"])
            tab = parse_table(r["views"]["nl"])
            s = env.init_state()
            path = []
            for j in range(MAX_STEPS):
                if env.is_goal(s):
                    break
                p = (head_probs(r, path, aid) if head is not None else
                     model_action_probs(m, tok, r, path, args.device, aid,
                                        view=args.view,
                                        align=(args.lm_hidden == "pre")))
                legal = env.legal(s)
                if args.tv_source == "live":
                    dcur = env.bfs(s)
                    tv = {}
                    for a in legal:
                        dn = env.bfs(env.step(s, a))
                        tv[a] = None if (dn is None or dcur is None) else dn
                else:
                    tv = {a: tab.get((env.step(s, a)[0], env.step(s, a)[1])) for a in legal}
                gate = bool(r["params"].get("gate"))
                if gate and not args.override_gate and args.tv_source != "live":
                    ch, ov, rr = decide(p, tv, "none", legal=legal)
                elif args.rule in ("s2", "s3", "s4"):
                    ch, ov, rr = decide_s(p, tv, args.rule, legal, args.beta, args.conf)
                else:
                    ch, ov, rr = decide(p, tv, args.rule, args.tau, args.gap, args.beta,
                                        legal=legal, tie=args.tie_break)
                if ch not in legal:
                    raise RuntimeError(f"选中非法动作 {ch} @ {r['sample_id']} j={j} legal={legal}")
                dcur = env.bfs(s)
                nxt = env.step(s, ch)
                good = int(dcur is not None and env.bfs(nxt) == dcur - 1)
                rows.append([r["sample_id"], name, r["template_id"].split("-")[-2], j,
                             list(s), ch, good, rr,
                             json.dumps(tv, ensure_ascii=False), int(ov),
                             json.dumps({a: round(p[a], 4) for a in legal}, ensure_ascii=False)])
                n_ov += int(ov)
                s = nxt
                path.append((ch, s))
            ok = 1 if (env.is_goal(s) and len(path) == len(r["answer"]["actions"])) else 0
            free.append([r["sample_id"], len(path), ok])
        k = sum(x[2] for x in free)
        st = stats(rows)
        out = {"tag": args.tag, "band": name, "rule": args.rule,
               "root": args.root, "seed": args.seed, "cond": args.cond,
               "view": args.view, "data_dir": ddir,
               "tau": args.tau, "gap": args.gap, "beta": args.beta,
               "head_hidden": args.head_hidden, "lm_hidden": args.lm_hidden,
               "full_ckpt": bool(args.full_ckpt),
               "override_gate": bool(args.override_gate),
               "free": free, "rows": rows, "n_override": n_ov, "stats": st}
        fp = os.path.join(args.out_dir, f"e12_{args.tag}_{name}.json")
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        print(f"[e12:{args.tag}:{name}] 解题 {k}/{len(free)}={k/max(len(free),1):.3f}  "
              f"覆盖 {n_ov} 次  a={st['a']:.3f} b={st['b']:.3f} 错误段均长={st['run_mean']:.2f} "
              f"-> {fp}", flush=True)
    print(f"[e12:{args.tag}] ALLDONE", flush=True)


if __name__ == "__main__":
    main()
