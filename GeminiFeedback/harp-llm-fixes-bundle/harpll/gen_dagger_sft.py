# -*- coding: utf-8 -*-
"""N-A: on-policy DAgger-SFT 数据生成。

BEST 在自己到达的状态上 rollout;每个可达状态记录一条 BFS 最短路续写。
产物可直接被 o1_cot.build_rows(fmt="cot") 消费:dagger_prefix 进入 prompt,
gold 后缀进入 completion,CE 掩码不覆盖模型前缀。

用法(VPS):
  python -m harpll.gen_dagger_sft --root out_k/best --seed 20261113 \
      --src data/t2long2,data/t2long3 --max-states 8 --out data/dagger2
  python -m harpll.gen_dagger_sft --root out_v8 --seed 20261113 \
      --src data/pilot_v8 --split train --limit 1 --max-states 2 \
      --out out_n/dagger_smoke
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from collections import Counter

from .t1_path import canonical_path
from .t1_value import (ACTIONS, T1Env, _a_ids, load_model, load_tok,
                       state_text)


def _gold_from_state(rec, state):
    """返回从 state 出发的确定性最短路 (actions, states)。"""
    params = copy.deepcopy(rec["params"])
    params["start"] = [state[0], state[1]]
    if state[2] and params.get("gate"):
        params["gate"] = None
    actions, cells = canonical_path(params)
    if actions is None:
        return None, None
    env = T1Env(params)
    s = env.init_state()
    states = []
    for a in actions:
        s = env.step(s, a)
        states.append((s[0], s[1], bool(s[2])))
    return actions, states


def _uniform_indices(n, k):
    if n <= k:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _make_record(src, source_id, prefix, state, gold_actions, gold_states,
                 topt, rollout_ok):
    rec = copy.deepcopy(src)
    rec["sample_id"] = source_id
    rec["pair_group"] = source_id
    rec["split_role"] = "train"
    rec["params"]["start"] = [state[0], state[1]]
    if state[2] and rec["params"].get("gate"):
        rec["params"]["gate"] = None
    rec["answer"] = {"actions": gold_actions,
                     "optimal_len": len(gold_actions)}
    rec["trajectory"] = {
        "cells": [[s[0], s[1]] for s in gold_states],
        "actions": gold_actions,
    }
    rec["complexity"] = dict(rec.get("complexity") or {})
    rec["complexity"]["path_len"] = len(gold_actions)
    sid = rec.get("struct_id") or {}
    rec["struct_id"] = dict(sid)
    base = str(sid.get("param_hash") or src.get("sample_id") or "src")[:24]
    rec["struct_id"]["param_hash"] = f"{base}-dg-{source_id}"
    rec["dagger_prefix"] = [
        {"action": a, "state": [s[0], s[1], int(s[2])]}
        for a, s in prefix
    ]
    rec["dagger_meta"] = {
        "source_sample_id": src.get("sample_id"),
        "source_topt": topt,
        "prefix_len": len(prefix),
        "state": [state[0], state[1], int(state[2])],
        "orig_start": src["params"]["start"],
        "orig_gate": src["params"].get("gate"),
        "rollout_ok": int(rollout_ok),
    }
    return rec


def generate(args):
    from .train_t3_grpo import batch_logits, idx4_tensor
    import torch

    torch.manual_seed(args.seed)
    recs = []
    for d in args.src.split(","):
        path = os.path.join(d, "samples.jsonl")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f]
        pool = [r for r in rows if r["family"] == "T1"
                and r["split_role"] == args.split
                and not r["answer"].get("unreachable")]
        if args.limit:
            pool = pool[:args.limit]
        print(f"[dagger] {d}: {len(pool)} 题", flush=True)
        recs.extend(pool)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.root, args.seed, "F0", device)
    model.eval()
    tok = load_tok()
    aid = _a_ids(tok)
    i4 = idx4_tensor(aid, device)

    out, seen = [], set()
    hist = Counter()
    n_rollout_ok = n_states = n_unreachable = 0
    with torch.no_grad():
        for ri, rec in enumerate(recs):
            env = T1Env(rec["params"])
            s = env.init_state()
            topt = env.bfs(s)
            if topt is None:
                continue
            path, candidates = [], []
            rollout_ok = 0
            for _ in range(topt + 8):
                if env.is_goal(s):
                    rollout_ok = int(len(path) == topt)
                    break
                if len(path) >= topt:
                    break
                legal = env.legal(s)
                if not legal:
                    break
                text = state_text(rec, path) + f"第{len(path) + 1}步: "
                lg = batch_logits(model, tok, [text], device)[:, i4]
                mask = torch.tensor([[1.0 if a in legal else 0.0
                                      for a in ACTIONS]], device=device)
                pm = torch.softmax(lg + (mask - 1.0) * 1e9, -1)
                ai = int(pm[0].argmax())
                a = ACTIONS[ai]
                s = env.step(s, a)
                path.append((a, s))
                d = env.bfs(s)
                if d is None:
                    n_unreachable += 1
                    break
                ga, gs = _gold_from_state(rec, s)
                if ga is not None and len(ga) == d:
                    candidates.append((list(path), s, ga, gs))
            n_rollout_ok += rollout_ok
            candidates = [c for c in candidates if c[2]]
            picks = _uniform_indices(len(candidates), args.max_states)
            for ci in picks:
                prefix, state, ga, gs = candidates[ci]
                key = (rec.get("sample_id"), tuple(a for a, _ in prefix),
                       tuple(state))
                if key in seen:
                    continue
                seen.add(key)
                source_id = f"DG-{ri:05d}-{len(prefix):02d}"
                out.append(_make_record(rec, source_id, prefix, state,
                                        ga, gs, topt, rollout_ok))
                hist[len(ga)] += 1
                n_states += 1
            if (ri + 1) % 25 == 0:
                print(f"[dagger] {ri + 1}/{len(recs)} states={n_states} "
                      f"rollout_ok={n_rollout_ok}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "samples.jsonl"), "w",
              encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {
        "n": len(out), "n_src": len(recs), "n_rollout_ok": n_rollout_ok,
        "n_states": n_states, "n_unreachable": n_unreachable,
        "max_states": args.max_states, "src": args.src,
        "split": args.split, "seed": args.seed,
        "len_hist": dict(sorted(hist.items())),
    }
    with open(os.path.join(args.out, "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"[dagger] saved {args.out}: {manifest}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out_k/best")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--src", default="data/t2long2,data/t2long3")
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-states", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.max_states < 1:
        ap.error("--max-states 必须 >=1")
    generate(args)


if __name__ == "__main__":
    main()
