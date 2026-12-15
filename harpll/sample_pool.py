# -*- coding: utf-8 -*-
"""H1:动作级采样池(保存完整轨迹,供共识方法离线评分)。

每题 k 条采样轨迹(T=1.0,合法 mask),保存动作序列/终态/长度/reached。
选择方法的评分由 consensus_eval.py 离线完成(BFS 只用于评分)。

用法(VPS):
  python -m harpll.sample_pool --root out_g1 --seed 20261113 --k 64 \
      --split-spec ood_len:data/pilot_v8 --out out_h/pool_g1_oodlen.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .t1_value import load_model, load_tok, _a_ids, T1Env, state_text, ACTIONS
from .train_t3_grpo import batch_logits, idx4_tensor


def sample_pool(model, tok, aid, pool, device, k, temp=1.0):
    """每题 k 条采样轨迹,保存完整轨迹(动作序列 + 终态)。"""
    was_training = model.training
    model.eval()
    i4 = idx4_tensor(aid, device)
    out = []
    with torch.no_grad():
        for pi, rec in enumerate(pool):
            env = T1Env(rec["params"])
            s0 = env.init_state()
            topt = env.bfs(s0)
            if topt is None:
                out.append({"sample_id": rec["sample_id"], "topt": None,
                            "trajs": []})
                continue
            trajs = [{"actions": [], "states": [(s0[0], s0[1], int(s0[2]))],
                      "s": s0, "done": False, "reached": 0}
                     for _ in range(k)]
            for _t in range(topt + 8):
                alive, texts = [], []
                for tr in trajs:
                    if tr["done"]:
                        continue
                    s = tr["s"]
                    if env.is_goal(s):
                        tr["done"] = True
                        tr["reached"] = 1
                        continue
                    legal = env.legal(s)
                    if not legal:
                        tr["done"] = True
                        continue
                    path = [(a, (st[0], st[1], bool(st[2])))
                            for a, st in zip(tr["actions"], tr["states"][1:])]
                    texts.append(state_text(rec, path)
                                 + f"第{len(path) + 1}步: ")
                    alive.append((tr, legal))
                if not alive:
                    break
                mask_rows = [[1.0 if a in legal else 0.0 for a in ACTIONS]
                             for (_tr, legal) in alive]
                lg = batch_logits(model, tok, texts, device)[:, i4]
                mask_t = torch.tensor(mask_rows, device=device)
                pm = torch.softmax((lg + (mask_t - 1.0) * 1e9) / temp, -1)
                for b, (tr, legal) in enumerate(alive):
                    ai = int(torch.multinomial(pm[b], 1))
                    a = ACTIONS[ai]
                    ns = env.step(tr["s"], a)
                    tr["actions"].append(a)
                    tr["states"].append([ns[0], ns[1], int(ns[2])])
                    tr["s"] = ns
            for tr in trajs:
                if env.is_goal(tr["s"]):
                    tr["reached"] = 1
                tr.pop("s", None)
            out.append({"sample_id": rec["sample_id"], "topt": topt,
                        "trajs": [{"actions": tr["actions"],
                                   "reached": tr["reached"],
                                   "len": len(tr["actions"])}
                                  for tr in trajs]})
            if (pi + 1) % 10 == 0:
                print(f"[pool] {pi + 1}/{len(pool)}", flush=True)
    if was_training:
        model.train()
    return out


SPECS = [
    ("ood_len", "data/pilot_v8"),
    ("ood_len2", "data/ood_len2"),
    ("ood_len3", "data/ood_len3"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out_g1")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--splits", default="ood_len,ood_len2,ood_len3")
    ap.add_argument("--data", default="",
                    help="覆盖所有 split 的数据目录(冒烟用)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", default="out_h")
    args = ap.parse_args()

    m = load_model(args.root, args.seed, "F0", args.device)
    tok = load_tok()
    aid = _a_ids(tok)
    os.makedirs(args.outdir, exist_ok=True)
    for split, data in SPECS:
        if split not in args.splits.split(","):
            continue
        if args.data:
            data = args.data
        recs = [json.loads(l) for l in
                open(os.path.join(data, "samples.jsonl"), encoding="utf-8")]
        pool = [r for r in recs
                if r["split_role"] == split and r["family"] == "T1"]
        print(f"[pool] {split}: n={len(pool)} k={args.k}", flush=True)
        rows = sample_pool(m, tok, aid, pool, args.device, args.k)
        out = os.path.join(args.outdir, f"pool_{split}.json")
        json.dump({"root": args.root, "seed": args.seed, "k": args.k,
                   "split": split, "rows": rows},
                  open(out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[pool] saved {out}", flush=True)


if __name__ == "__main__":
    main()
