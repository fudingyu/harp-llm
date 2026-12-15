# -*- coding: utf-8 -*-
"""实验 9:上下文长度 OOD 的直接检验。

动机(docs/CONTEXT-LENGTH-OOD-2026-12-03.md):
  深带 prompt token 长度 845-1295,训练集中位 285、max 449
  ⇒ 训练与评测的上下文长度**完全不重叠**。
  按 token 长度分箱,成功率 80%→0% 单调下降,AUC=0.856。

  但这个相关有一个致命的自相关问题:
  脱轨越晚 ⇒ 该步 prompt 越长 ⇒ "脱轨步 vs token 长度"必然正相关。
  必须用**固定步号**的检验:在同一步号上,比较不同题目的正确率。

本脚本做三件事:
  1. **逐步记录**:每题每步的 (step, prompt_token_len, ok),用于固定步号比较;
  2. **固定步号分层**:在 step=5/10/15/... 上,按该步 prompt 长度分箱算正确率;
  3. **截断对照**:同一批题,把 prompt 截断到 640 token 再评一次,
     看深带成功率是否变化(定性判断长度 OOD 是否为主因)。

用法(VPS):
  python -m harpll.len_probe --root out_k/best --data data/ood_len3 \
      --split ood_len3 --out out_l9/len_probe.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .t1_value import (load_model, load_tok, _a_ids, T1Env, state_text,
                       ACTIONS)
from .train_t3_grpo import batch_logits, idx4_tensor


def probe(model, tok, aid, pool, device, truncate=0):
    """逐步贪心,记录 (sid, step, tok_len, ok, legal_n)。

    truncate>0 时,把 prompt **左侧**截断到该 token 数(保留末尾,即最近的步骤)。
    """
    i4 = idx4_tensor(aid, device)
    envs = [T1Env(r["params"]) for r in pool]
    states = [e.init_state() for e in envs]
    paths = [[] for _ in pool]
    topts = [e.bfs(s) for e, s in zip(envs, states)]
    rows, per = [], []
    active = [i for i in range(len(pool)) if topts[i] is not None]
    maxT = max((topts[i] or 0) + 8 for i in active) if active else 0
    for _t in range(maxT):
        batch = []
        for i in active:
            e, s, L = envs[i], states[i], len(paths[i])
            if L >= topts[i] or not e.legal(s):
                continue
            batch.append(i)
        active = batch
        if not batch:
            break
        texts, tlens, orig_tlens = [], [], []
        for i in batch:
            txt = state_text(pool[i], paths[i]) + f"第{len(paths[i]) + 1}步: "
            ids = tok(txt)["input_ids"]
            orig_tlens.append(len(ids))
            if truncate > 0 and len(ids) > truncate:
                ids = ids[-truncate:]
                txt = tok.decode(ids, skip_special_tokens=False)
            tlens.append(len(ids))
            texts.append(txt)
        with torch.no_grad():
            lg = batch_logits(model, tok, texts, device)
            p4 = torch.softmax(lg[:, i4], -1)
        for b, i in enumerate(batch):
            e, s = envs[i], states[i]
            legal = e.legal(s)
            pv = {a: float(p4[b, k]) for k, a in enumerate(ACTIONS)}
            top = max(legal, key=lambda a: pv[a])
            dcur = e.bfs(s)
            keep = [a for a in legal
                    if (lambda d2: d2 is not None and d2 == dcur - 1)
                    (e.bfs(e.step(s, a)))]
            rows.append({"sid": pool[i]["sample_id"],
                         "step": len(paths[i]) + 1,
                         "tok_len": tlens[b],
                         "orig_tok_len": orig_tlens[b],
                         "ok": int(top in keep),
                         "n_keep": len(keep),
                         "topt": topts[i]})
            s2 = e.step(s, top)
            states[i] = s2
            paths[i].append((top, s2))

    for i, rec in enumerate(pool):
        mine = [r for r in rows if r["sid"] == rec["sample_id"]]
        per.append({"sid": rec["sample_id"], "topt": topts[i],
                    "n_steps": len(mine),
                    "success": int(len(mine) == topts[i]
                                   and all(r["ok"] for r in mine)
                                   and len(mine) > 0)})
    return rows, per


def summarize(rows, per, tag):
    """固定步号分层:在同一步号上比较不同 token 长度的正确率。"""
    out = {"tag": tag, "n_rows": len(rows),
           "success": round(sum(r["success"] for r in per)
                            / max(len(per), 1), 4),
           "mean_tok_len": round(sum(r["tok_len"] for r in rows)
                                 / max(len(rows), 1), 1)}
    # 全局:按 token 长度分箱
    rs = sorted(rows, key=lambda x: x["tok_len"])
    n = len(rs)
    bins = []
    for i in range(0, n, max(1, n // 6)):
        v = rs[i:i + max(1, n // 6)]
        if not v:
            continue
        bins.append({"tok_lo": v[0]["tok_len"], "tok_hi": v[-1]["tok_len"],
                     "n": len(v),
                     "acc": round(sum(x["ok"] for x in v) / len(v), 4)})
    out["global_bins"] = bins

    # 固定步号:在每个步号上,按 token 长度中位数分组
    out["fixed_step"] = {}
    for st in [3, 5, 8, 12, 16, 20, 25, 30]:
        v = [r for r in rows if r["step"] == st]
        if len(v) < 6:
            continue
        v.sort(key=lambda x: x["tok_len"])
        mid = len(v) // 2
        lo, hi = v[:mid], v[mid:]
        out["fixed_step"][str(st)] = {
            "n": len(v),
            "tok_lo_mean": round(sum(x["tok_len"] for x in lo) / len(lo), 1),
            "tok_hi_mean": round(sum(x["tok_len"] for x in hi) / len(hi), 1),
            "acc_short": round(sum(x["ok"] for x in lo) / len(lo), 4),
            "acc_long": round(sum(x["ok"] for x in hi) / len(hi), 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--data", default="data/ood_len3")
    ap.add_argument("--split", default="ood_len3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--truncate", type=int, default=0,
                    help=">0 时把 prompt 左截断到该 token 数(保留末尾)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs
            if r["split_role"] == args.split and r["family"] == "T1"]
    if args.limit:
        pool = pool[:args.limit]
    print(f"[len] pool={len(pool)} truncate={args.truncate}", flush=True)

    m = load_model(args.root, args.seed, "F0", args.device)
    tok = load_tok()
    aid = _a_ids(tok)
    rows, per = probe(m, tok, aid, pool, args.device, args.truncate)
    s = summarize(rows, per, f"trunc={args.truncate}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"root": args.root, "split": args.split,
               "truncate": args.truncate, "summary": s},
              open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[len]", json.dumps(s, ensure_ascii=False), flush=True)
    print(f"[len] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
