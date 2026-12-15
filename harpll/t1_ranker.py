# -*- coding: utf-8 -*-
"""并列候选学习式重排(B 线 §7 ④ 的"合法候选内排序"训练目标)。

特征(每候选) = [候选续写文本末层隐状态(1024), rollout goal(1), rollout n(1),
               模型概率(1), 落点自由度 n1(1), 邻域自由度 n2(1)]。
标签 = train split gold 路径上, 门控候选集内 gold=1 其余=0。
模型 = 成对 logistic(φ_gold − φ_other), numpy 实现。
用法:
  python -m harpll.t1_ranker extract --root out_v5 --seed 20261113 --dir out_t1_ranker
  python -m harpll.t1_ranker train --dir out_t1_ranker --seeds 20261113,...
  python -m harpll.t1_ranker filter --root out_v5 --seed 20261113 \
      --splits ood_len --dir out_t1_ranker --dump
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np

from .t1_value import (T1Env, load_model, load_tok, encode, cand_text,
                       model_action_probs, _rollout_score, _a_ids,
                       eval_actions, run_gate_rollout, state_text)


def _tie_cand(env, s, legal):
    """门控候选集(与 run_gate_rollout 同口径; gate 题回退全部合法)。"""
    if env.gate:
        return legal
    man = lambda st: abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])
    m1 = {x: man(env.step(s, x)) for x in legal}
    mmin = min(m1.values())
    if mmin < man(s):
        return [x for x in legal if m1[x] == mmin]
    return legal


def _free_feats(env, s1):
    n1 = len(env.legal(s1))
    n2 = 0
    for a in env.legal(s1):
        s2 = env.step(s1, a)
        n2 += len(env.legal(s2))
    return n1, n2


def cmd_extract(args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tok()
    m = load_model(args.root, args.seed, args.cond, device)
    aid = _a_ids(tok)
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == "train"
            and r["family"] == "T1"]
    texts, feats, labels, meta = [], [], [], []
    n_tie = 0
    for rec in pool:
        env = T1Env(rec["params"])
        s = env.init_state()
        gold = rec["answer"]["actions"]
        path = []
        for k, g in enumerate(gold):
            legal = env.legal(s)
            cand = _tie_cand(env, s, legal)
            if len(cand) > 1 and g in cand:
                n_tie += 1
                ro = {x: _rollout_score(env, env.step(s, x)) for x in cand}
                p = model_action_probs(m, tok, rec, path, device, aid)
                for x in cand:
                    s1 = env.step(s, x)
                    n1, n2 = _free_feats(env, s1)
                    texts.append(cand_text(rec, path, x, s1))
                    feats.append([ro[x][0], ro[x][1], p[x], n1, n2])
                    labels.append(1 if x == g else 0)
                    meta.append({"sid": rec["sample_id"], "k": k, "x": x})
            s = env.step(s, g)
            path.append((g, s))
    H = encode(m, tok, texts, device, batch=64).numpy().astype(np.float32)
    X = np.concatenate([H, np.array(feats, dtype=np.float32)], axis=1)
    os.makedirs(args.dir, exist_ok=True)
    out = os.path.join(args.dir, f"ranker_feat_seed{args.seed}.npz")
    np.savez_compressed(out, X=X, y=np.array(labels, dtype=np.int8),
                        meta=np.array(json.dumps(meta)))
    print(f"[extract] seed{args.seed}: tie 状态 {n_tie}, 样本 {len(labels)}, "
          f"正例 {sum(labels)}, X={X.shape} -> {out}", flush=True)


def cmd_train(args):
    Xs, ys, meta = [], [], []
    for si, s in enumerate(args.seeds.split(",")):
        d = np.load(os.path.join(args.dir, f"ranker_feat_seed{s.strip()}.npz"),
                    allow_pickle=True)
        Xs.append(d["X"])
        ys.append(d["y"])
        meta += [dict(m, si=si) for m in json.loads(str(d["meta"]))]
    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    sids = sorted({(m["si"], m["sid"]) for m in meta})
    rng = random.Random(0)
    rng.shuffle(sids)
    val = set(sids[:max(1, len(sids) // 10)])
    va = np.array([(m["si"], m["sid"]) in val for m in meta])
    groups = {}
    for i, m in enumerate(meta):
        groups.setdefault((m["si"], m["sid"], m["k"]), []).append(i)
    pairs = []
    for ii in groups.values():
        pos = [i for i in ii if y[i] == 1]
        neg = [i for i in ii if y[i] == 0]
        if len(pos) == 1 and neg:
            for j in neg:
                pairs.append((pos[0], j))
    mu = X[~va].mean(0)
    sd = X[~va].std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    lr = args.lr
    order = list(range(len(pairs)))
    for ep in range(args.epochs):
        random.Random(ep).shuffle(order)
        for q in order:
            i, j = pairs[q]
            if va[i] or va[j]:
                continue
            z = Z[i] - Z[j]
            p = 1.0 / (1.0 + np.exp(-float(w @ z) - b))
            g = p - 1.0
            w -= lr * g * z
            b -= lr * g

    def rank_acc(mask):
        c = t = 0
        for ii in groups.values():
            if not all(mask[i] for i in ii):
                continue
            sc = [float(w @ Z[i]) + b for i in ii]
            top = max(sc)
            win = [ii[q] for q in range(len(ii)) if sc[q] == top]
            gt = [i for i in ii if y[i] == 1][0]
            t += 1
            c += int(gt in win)
        return c, t

    def baseline(mask, cols):
        c = t = 0
        for ii in groups.values():
            if not all(mask[i] for i in ii):
                continue
            key = lambda i: tuple(X[i][j] for j in cols)
            top = max(key(i) for i in ii)
            win = [i for i in ii if key(i) == top]
            gt = [i for i in ii if y[i] == 1][0]
            t += 1
            c += int(gt in win)
        return c, t

    tr = ~va
    print(f"[train] pairs={len(pairs)} dim={Z.shape[1]} "
          f"val_groups={sum(1 for ii in groups.values() if all(va[i] for i in ii))}",
          flush=True)
    print(f"[train] rank acc: train {rank_acc(tr)} val {rank_acc(va)}", flush=True)
    print(f"[train] baseline rollout: train {baseline(tr, [1024, 1025])} "
          f"val {baseline(va, [1024, 1025])}", flush=True)
    print(f"[train] baseline prob:   train {baseline(tr, [1026])} "
          f"val {baseline(va, [1026])}", flush=True)
    np.savez_compressed(os.path.join(args.dir, "ranker.npz"),
                        w=w, b=np.array(b), mu=mu, sd=sd)


def load_ranker(path):
    d = np.load(path)
    return d["w"], float(d["b"]), d["mu"], d["sd"]


def run_gate_learned(model, tok, rec, device, aid, ranker, max_steps):
    """门控 + rollout 纪律保留, 但并列处由学习式重排决定(替代模型概率)。"""
    w, b, mu, sd = ranker
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    man = lambda st: abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = _tie_cand(env, s, legal)
        if len(cand) > 1:
            texts, feats = [], []
            ro = {x: _rollout_score(env, env.step(s, x)) for x in cand}
            p = model_action_probs(model, tok, rec, path, device, aid)
            for x in cand:
                s1 = env.step(s, x)
                n1, n2 = _free_feats(env, s1)
                texts.append(cand_text(rec, path, x, s1))
                feats.append([ro[x][0], ro[x][1], p[x], n1, n2])
            H = encode(model, tok, texts, device, batch=16).numpy().astype(
                np.float32)
            X = np.concatenate([H, np.array(feats, dtype=np.float32)], axis=1)
            Z = (X - mu) / sd
            scores = Z @ w + b
            top = max(scores)
            win = [cand[q] for q in range(len(cand)) if scores[q] == top]
            a = win[0]
        else:
            a = cand[0]
        s = env.step(s, a)
        path.append((a, s))
    return [x for x, _ in path]


def run_gate_learned2(model, tok, rec, device, aid, ranker, max_steps):
    """L2: 严格 rollout 有唯一最优时照旧; 完全平局处才用学习式重排。"""
    w, b, mu, sd = ranker
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    man = lambda st: abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = _tie_cand(env, s, legal)
        if len(cand) > 1:
            sc = {x: _rollout_score(env, env.step(s, x)) for x in cand}
            bst = max(sc.values())
            strict = [x for x in cand if sc[x] == bst]
            if len(strict) < len(cand):
                cand = strict
        if len(cand) > 1:
            texts, feats = [], []
            ro = {x: _rollout_score(env, env.step(s, x)) for x in cand}
            p = model_action_probs(model, tok, rec, path, device, aid)
            for x in cand:
                s1 = env.step(s, x)
                n1, n2 = _free_feats(env, s1)
                texts.append(cand_text(rec, path, x, s1))
                feats.append([ro[x][0], ro[x][1], p[x], n1, n2])
            H = encode(model, tok, texts, device, batch=16).numpy().astype(
                np.float32)
            X = np.concatenate([H, np.array(feats, dtype=np.float32)], axis=1)
            Z = (X - mu) / sd
            scores = Z @ w + b
            top = max(scores)
            win = [cand[q] for q in range(len(cand)) if scores[q] == top]
            a = win[0]
        else:
            a = cand[0]
        s = env.step(s, a)
        path.append((a, s))
    return [x for x, _ in path]


def cmd_filter(args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tok()
    m = load_model(args.root, args.seed, args.cond, device)
    aid = _a_ids(tok)
    ranker = load_ranker(os.path.join(args.ranker, "ranker.npz"))
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    os.makedirs(args.dir, exist_ok=True)
    out = {}
    for sp in args.splits.split(","):
        pool = [r for r in recs if r["split_role"] == sp
                and r["family"] == "T1"]
        n_ok = 0
        runner = run_gate_learned2 if args.l2 else run_gate_learned
        for i, rec in enumerate(pool):
            acts = runner(m, tok, rec, device, aid, ranker,
                          max_steps=args.max_steps)
            ok, _ = eval_actions(rec, acts)
            n_ok += int(ok)
            out[rec["sample_id"]] = acts
            if (i + 1) % 20 == 0:
                print(f"[learned] {sp} {i+1}/{len(pool)} ok={n_ok}", flush=True)
        print(f"[learned] {sp}: {n_ok}/{len(pool)} = "
              f"{n_ok/max(len(pool),1):.3f}", flush=True)
        out[f"__{sp}"] = {"n": len(pool), "ok": n_ok}
    if args.dump:
        with open(os.path.join(args.dir, "learned_actions.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("extract", "train", "filter"))
    ap.add_argument("--root", default="out_v5")
    ap.add_argument("--data", default="data/pilot_v5")
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--seeds", default="20261113")
    ap.add_argument("--splits", default="ood_len")
    ap.add_argument("--dir", default="out_t1_ranker")
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--ranker", default="out_t1_ranker",
                    help="已训练 ranker.npz 所在目录")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--l2", action="store_true",
                    help="L2: rollout 优先, 仅严格平局处用 ranker")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    {"extract": cmd_extract, "train": cmd_train,
     "filter": cmd_filter}[args.mode](args)


if __name__ == "__main__":
    main()
