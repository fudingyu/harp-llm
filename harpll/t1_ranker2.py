# -*- coding: utf-8 -*-
"""① 协议自身轨迹的 tie 状态重训 ranker（修协变量偏移,PREREG-B线封账条款）。

与 t1_ranker.py 的三点不同:
  1. 轨迹来源 = 协议(gate+rollout)自己在 train split 上走出的轨迹(含走歪后的状态),
     不是 gold 轨迹 —— 修"训练分布(gold tie,模型近乎全对) vs 推理分布(走歪 tie)"的
     协变量偏移(⑧ 判负的根因)。
  2. 标签 = oracle 最优性(候选步后仍能以最短总长完赛 = 1), 不是"是否等于 gold 动作"
     (走歪后 gold 动作可能非法/无意义)。允许多正例。
  3. 特征组 = 门控候选全集(rollout 收窄前), 使 L1(替换 rollout)与 L2(仅严格平局)
     两个评测臂共用同一份特征。

标签口径声明: oracle(env.bfs + min_answer_steps) 只用于**训练标签**,推理时
ranker 只看特征(隐状态/rollout 计分/模型概率/自由度), 不读 oracle —— 与
t1_value.py 的既有口径一致(oracle 只进训练侧)。

用法:
  python -m harpll.t1_ranker2 extract --root out_v8 --data data/pilot_v8 \
      --seed 20261113 --dir out_t1_ranker2 --split-role train
  python -m harpll.t1_ranker2 train --dir out_t1_ranker2 --seeds 20261113,...
  python -m harpll.t1_ranker2 filter --root out_v8 --data data/pilot_v8 \
      --seed 20261113 --splits ood_len --ranker out_t1_ranker2 --dir out_t1_ranker2 --dump [--l2]
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np

from .t1_value import (T1Env, load_model, load_tok, encode, cand_text,
                       model_action_probs, _rollout_score, _a_ids,
                       eval_actions)
from .t1_ranker import _tie_cand, _free_feats, load_ranker, run_gate_learned2


def _oracle_label(env: T1Env, s1, steps_taken: int, opt_total: int) -> int:
    """候选步到 s1 后,总长(已走+1+余下最短)是否仍等于全程真最优 opt_total。
    opt_total = env.bfs(env.init_state())(真最优总长,非曼哈顿下界)。1=能, 0=不能。"""
    d = env.bfs(s1)
    if d is None:
        return 0
    return int(steps_taken + 1 + d == opt_total)


def _protocol_step(model, tok, rec, env, s, path, device, aid):
    """复刻 run_gate_rollout 的单步决策,返回 (a, cand_full, ro)。"""
    legal = env.legal(s)
    if not legal:
        return None, [], {}
    cand = _tie_cand(env, s, legal)
    cand_full = list(cand)
    ro = {x: _rollout_score(env, env.step(s, x)) for x in cand_full}
    if len(cand) > 1:
        b = max(ro[x] for x in cand)
        tied = [x for x in cand if ro[x] == b]
        if len(tied) < len(cand):
            cand = tied
    p = model_action_probs(model, tok, rec, path, device, aid)
    a = max(cand, key=lambda x: p[x])
    return a, cand_full, ro


def cmd_extract(args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.mem_frac and device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
        print(f"[extract2] mem_frac={args.mem_frac} (co-run safety cap)", flush=True)
    tok = load_tok()
    m = load_model(args.root, args.seed, args.cond, device)
    aid = _a_ids(tok)
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == args.split_role
            and r["family"] == "T1"]
    texts, feats, labels, meta = [], [], [], []
    n_tie = n_grp = n_pos1 = n_skip = 0
    opt_hist = []
    for ri, rec in enumerate(pool):
        env = T1Env(rec["params"])
        s = env.init_state()
        path = []
        opt_total = env.bfs(env.init_state())
        if opt_total is None:
            continue                 # 不可达(数据生成已排除,防御)
        for k in range(args.max_steps):
            if env.is_goal(s) and len(path) >= env.min_answer_steps():
                break
            a, cand_full, ro = _protocol_step(
                m, tok, rec, env, s, path, device, aid)
            if a is None:
                break
            if len(cand_full) > 1:
                n_tie += 1
                labs = {x: _oracle_label(env, env.step(s, x), len(path),
                                         opt_total)
                        for x in cand_full}
                n_opt = sum(labs.values())
                opt_hist.append(n_opt)
                if n_opt == 0:
                    n_skip += 1          # 协议已不可恢复,无正例可学
                else:
                    n_grp += 1
                    n_pos1 += int(n_opt == 1)
                    p = model_action_probs(m, tok, rec, path, device, aid)
                    for x in cand_full:
                        s1 = env.step(s, x)
                        n1, n2 = _free_feats(env, s1)
                        texts.append(cand_text(rec, path, x, s1))
                        feats.append([ro[x][0], ro[x][1], p[x], n1, n2])
                        labels.append(labs[x])
                        meta.append({"sid": rec["sample_id"], "k": k, "x": x})
            s = env.step(s, a)
            path.append((a, s))
        if (ri + 1) % 150 == 0:
            print(f"[extract2] {ri+1}/{len(pool)} tie={n_tie} grp={n_grp} "
                  f"samples={len(labels)}", flush=True)
    H = encode(m, tok, texts, device, batch=args.encode_batch).numpy().astype(np.float32)
    X = np.concatenate([H, np.array(feats, dtype=np.float32)], axis=1)
    os.makedirs(args.dir, exist_ok=True)
    out = os.path.join(args.dir, f"ranker2_feat_seed{args.seed}.npz")
    np.savez_compressed(out, X=X, y=np.array(labels, dtype=np.int8),
                        meta=np.array(json.dumps(meta)))
    from collections import Counter
    print(f"[extract2] seed{args.seed}: tie 状态 {n_tie}, 可学组 {n_grp} "
          f"(单正例 {n_pos1}, 跳过全负 {n_skip}), 样本 {len(labels)} "
          f"正例 {sum(labels)}, X={X.shape} -> {out}", flush=True)
    print(f"[extract2] 组内最优候选数分布: "
          f"{dict(sorted(Counter(opt_hist).items()))}", flush=True)


def cmd_train(args):
    Xs, ys, meta = [], [], []
    for si, s in enumerate(args.seeds.split(",")):
        d = np.load(os.path.join(args.dir, f"ranker2_feat_seed{s.strip()}.npz"),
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
        for i in pos:                     # 多正例: pos×neg 全配对
            for j in neg:
                pairs.append((i, j))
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

    def rank_acc(mask, subset=None):
        c = t = 0
        for ii in groups.values():
            if not all(mask[i] for i in ii):
                continue
            if subset is not None and not subset(ii):
                continue
            sc = [float(w @ Z[i]) + b for i in ii]
            top = max(sc)
            win = [ii[q] for q in range(len(ii)) if sc[q] == top]
            t += 1
            c += int(any(y[i] == 1 for i in win))
        return c, t

    def baseline(mask, cols, subset=None):
        c = t = 0
        for ii in groups.values():
            if not all(mask[i] for i in ii):
                continue
            if subset is not None and not subset(ii):
                continue
            key = lambda i: tuple(X[i][j] for j in cols)
            top = max(key(i) for i in ii)
            win = [i for i in ii if key(i) == top]
            t += 1
            c += int(any(y[i] == 1 for i in win))
        return c, t

    tr = ~va
    multi = lambda ii: sum(y[i] == 1 for i in ii) > 1
    print(f"[train2] pairs={len(pairs)} dim={Z.shape[1]} "
          f"groups={len(groups)} multi-pos={sum(1 for ii in groups.values() if multi(ii))}",
          flush=True)
    print(f"[train2] rank acc: train {rank_acc(tr)} val {rank_acc(va)}", flush=True)
    print(f"[train2]   其中多正例组: train {rank_acc(tr, multi)} "
          f"val {rank_acc(va, multi)} (任意最优即对)", flush=True)
    print(f"[train2] baseline rollout: train {baseline(tr, [1024, 1025])} "
          f"val {baseline(va, [1024, 1025])}", flush=True)
    print(f"[train2] baseline prob:   train {baseline(tr, [1026])} "
          f"val {baseline(va, [1026])}", flush=True)
    np.savez_compressed(os.path.join(args.dir, "ranker2.npz"),
                        w=w, b=np.array(b), mu=mu, sd=sd)


def run_gate_ranker2(model, tok, rec, device, aid, ranker, max_steps, l2=False):
    """L1(默认): 门控候选全集上 ranker 替换 rollout+prob。
    L2(--l2): rollout 先收窄到严格最优,ranker 只在收窄后仍 >1 时接管。"""
    w, b, mu, sd = ranker
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = _tie_cand(env, s, legal)
        if len(cand) > 1:
            ro = {x: _rollout_score(env, env.step(s, x)) for x in cand}
            if l2:
                bst = max(ro[x] for x in cand)
                tied = [x for x in cand if ro[x] == bst]
                if len(tied) < len(cand):
                    cand = tied
            if len(cand) > 1:
                texts, feats = [], []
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
                sc = Z @ w + b
                top = max(sc)
                win = [cand[q] for q in range(len(cand)) if sc[q] == top]
                a = win[0]
            else:
                a = cand[0]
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
    ranker = load_ranker(os.path.join(args.ranker, "ranker2.npz"))
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    os.makedirs(args.dir, exist_ok=True)
    out = {}
    for sp in args.splits.split(","):
        pool = [r for r in recs if r["split_role"] == sp
                and r["family"] == "T1"]
        n_ok = 0
        for i, rec in enumerate(pool):
            acts = run_gate_ranker2(m, tok, rec, device, aid, ranker,
                                    max_steps=args.max_steps, l2=args.l2)
            ok, _ = eval_actions(rec, acts)
            n_ok += int(ok)
            out[rec["sample_id"]] = acts
            if (i + 1) % 20 == 0:
                print(f"[ranker2] {sp} {i+1}/{len(pool)} ok={n_ok}", flush=True)
        print(f"[ranker2] {sp}: {n_ok}/{len(pool)} = "
              f"{n_ok/max(len(pool),1):.3f}", flush=True)
        out[f"__{sp}"] = {"n": len(pool), "ok": n_ok}
    if args.dump:
        suffix = "l2" if args.l2 else "l1"
        with open(os.path.join(args.dir, f"ranker2_{suffix}_actions.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("extract", "train", "filter"))
    ap.add_argument("--root", default="out_v8")
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--seeds", default="20261113")
    ap.add_argument("--splits", default="ood_len")
    ap.add_argument("--split-role", default="train")
    ap.add_argument("--dir", default="out_t1_ranker2")
    ap.add_argument("--ranker", default="out_t1_ranker2")
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--l2", action="store_true",
                    help="L2: rollout 优先, 仅严格平局处用 ranker2")
    ap.add_argument("--device", default=None)
    ap.add_argument("--mem-frac", type=float, default=0.0,
                    help="与其他任务共卡时给本进程的显存上限比例(0=不限)")
    ap.add_argument("--encode-batch", type=int, default=64)
    args = ap.parse_args()
    {"extract": cmd_extract, "train": cmd_train,
     "filter": cmd_filter}[args.mode](args)


if __name__ == "__main__":
    main()
