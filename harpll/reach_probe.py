# -*- coding: utf-8 -*-
"""测"脱轨后状态是否可达":决定 O 轮 DAgger 是否因实现缺陷而失败。

动机(docs/SECOND-OPINION-ASSESSMENT §19):
  §18 测出脱轨后 forced acc 只有 0.443(≈随机 0.33),且 δ=8 也只救回 2/34 题。
  `gen_dagger_sft.py` 的 rollout 在 `len(path) >= topt` 就 break,
  `candidates` 还要求 `len(ga) == d`。
  ⇒ 若脱轨后模型走进 `env.bfs(s) is None` 的死区,DAgger 结构上收集不到这些状态。

本脚本测:脱轨后的轨迹里,
  1. 有多少题最后状态不可达(bfs is None)
  2. 有多少步落在不可达区
  3. 若把 rollout 延长到 topt+8,能收集到多少"偏离状态"

用法(VPS):
  python -m harpll.reach_probe --root out_k/best --data data/ood_len3 \
      --split ood_len3 --out out_reach/best_ood_len3.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .t1_value import (load_model, load_tok, _a_ids, T1Env, state_text,
                       ACTIONS)
from .train_t3_grpo import batch_logits, idx4_tensor


def probe_reach(model, tok, aid, pool, device, extra=8):
    """跑贪心 rollout 到 topt+extra,记录每步是否可达、偏离程度。"""
    envs = [T1Env(r["params"]) for r in pool]
    states = [e.init_state() for e in envs]
    paths = [[] for _ in pool]
    topts = [e.bfs(s) for e, s in zip(envs, states)]
    i4 = idx4_tensor(aid, device)
    active = [i for i in range(len(pool)) if topts[i] is not None]
    maxT = max((topts[i] or 0) + extra for i in active) if active else 0

    # 每题逐步记录:(step, bfs, is_goal)
    trace = {i: [] for i in range(len(pool))}
    for _t in range(maxT):
        batch = []
        for i in active:
            e, s, L = envs[i], states[i], len(paths[i])
            if e.is_goal(s) or L >= (topts[i] or 0) + extra or not e.legal(s):
                continue
            batch.append(i)
        active = batch
        if not batch:
            break
        texts = [state_text(pool[i], paths[i]) + f"第{len(paths[i]) + 1}步: "
                 for i in batch]
        with torch.no_grad():
            lg = batch_logits(model, tok, texts, device)
            p4 = torch.softmax(lg[:, i4], -1)
        for b, i in enumerate(batch):
            e, s = envs[i], states[i]
            legal = e.legal(s)
            pv = {a: float(p4[b, k]) for k, a in enumerate(ACTIONS)}
            top = max(legal, key=lambda a: pv[a])
            s2 = e.step(s, top)
            d2 = e.bfs(s2)
            trace[i].append({
                "step": len(paths[i]) + 1,
                "bfs": (None if d2 is None else d2),
                "goal": int(e.is_goal(s2)),
            })
            states[i] = s2
            paths[i].append((top, s2))

    rows = []
    for i, rec in enumerate(pool):
        t = trace[i]
        topt = topts[i]
        if topt is None:
            continue
        # 首次脱轨 = 首个 bfs 不为 (topt - step) 的步
        derail = None
        for k, x in enumerate(t, 1):
            if x["bfs"] is None or x["bfs"] != topt - k:
                derail = k
                break
        last = t[-1] if t else None
        rows.append({
            "sid": rec["sample_id"], "topt": topt,
            "n_steps": len(t), "derail_step": derail,
            "reached_goal": int(any(x["goal"] for x in t)),
            "goal_step": next((k for k, x in enumerate(t, 1) if x["goal"]),
                              None),
            "last_bfs": (last["bfs"] if last else None),
            "last_unreachable": int(last is not None and last["bfs"] is None),
            # 脱轨后的步里,有多少落在不可达区
            "post_derail_unreach": sum(
                1 for x in (t[derail - 1:] if derail else [])
                if x["bfs"] is None),
            "post_derail_steps": (len(t) - (derail - 1)) if derail else 0,
        })
    return rows


def summarize(rows):
    der = [r for r in rows if r["derail_step"] is not None]
    out = {
        "n_problems": len(rows),
        "n_derailed": len(der),
        "n_reached_goal": sum(r["reached_goal"] for r in rows),
        "n_reached_goal_within_topt": sum(
            1 for r in rows if r["reached_goal"]
            and r["goal_step"] is not None and r["goal_step"] <= r["topt"]),
        # 关键:脱轨题的最后状态是否不可达
        "n_derailed_last_unreachable": sum(r["last_unreachable"] for r in der),
        "n_derailed_last_reachable": sum(
            1 - r["last_unreachable"] for r in der),
        "post_derail_steps_total": sum(r["post_derail_steps"] for r in der),
        "post_derail_unreach_total": sum(r["post_derail_unreach"] for r in der),
    }
    # DAgger 可收集性:若把 break 条件从 topt 放宽到 topt+8,
    # 能多收集多少"可达的偏离状态"
    collectible = 0
    for r in der:
        if not r["last_unreachable"]:
            collectible += r["post_derail_steps"]
    out["collectible_post_derail_states"] = collectible
    return out


SPECS = [("ood_len", "data/pilot_v8"), ("ood_len2", "data/ood_len2"),
         ("ood_len3", "data/ood_len3")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--split", default="ood_len3")
    ap.add_argument("--data", default="data/ood_len3")
    ap.add_argument("--all-bands", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = load_model(args.root, args.seed, "F0", args.device)
    tok = load_tok()
    aid = _a_ids(tok)

    specs = SPECS if args.all_bands else [(args.split, args.data)]
    res = {"root": args.root, "rows": []}
    for split, data in specs:
        with open(os.path.join(data, "samples.jsonl"), encoding="utf-8") as f:
            recs = [json.loads(l) for l in f]
        pool = [r for r in recs
                if r["split_role"] == split and r["family"] == "T1"]
        if not pool:
            continue
        rows = probe_reach(m, tok, aid, pool, args.device)
        s = summarize(rows)
        s["split"] = split
        print(f"[reach] {split}: {json.dumps(s, ensure_ascii=False)}",
              flush=True)
        res["rows"].append(s)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"[reach] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
