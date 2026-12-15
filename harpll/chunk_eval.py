# -*- coding: utf-8 -*-
"""实验 9:分块输出(5 步一块,块间 replan)。

动机(docs/DETOUR-HYPOTHESIS-REFUTED-2026-12-03.md §7):
  数据侧三条路(增广/长度对照/加权)全部失败。绕行假设已被推翻
  (真正的主因是障碍密度)。
  **分块输出是唯一不依赖任何已被推翻假设的干预** —— 它直接对抗复合误差。

依据:
  - `arXiv:2610.01626`:注入的动作误差**常放大而非收缩**,需显式闭环;
  - `arXiv:2507.09061`:分块 + 探索性示范可**避免指数复合误差**;
  - `arXiv:2608.02547`:分块的好处来自非马尔可夫表达力 + 减复合误差。

做法:
  - 训练时把步骤行按 5 步一组,组内用 `块` 标记,组间插入 `重规划` 提示;
  - 推理时同样按 5 步一块生成:块内自回归生成 5 个动作(带合法掩码),
    块末把实际到达状态写回,再生成下一块。

  与基线的唯一差异 = **输出的组织方式**。不改数据分布、不改长度、不改权重。

关键实现选择:
  - 块内仍用"第k步"编号(保留步号这个必需信号,见 j1 实验);
  - 块间插入 `[重规划]` 行,提示模型重新看当前状态;
  - 推理时块间**不做 oracle 重算**(只用模型自己的输出),保证纯模型能力线。

用法(VPS):
  python -m harpll.chunk_eval --root out_k/best --data data/ood_len3 \
      --split ood_len3 --chunk 5 --out out_c9/best_chunk5.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .t1_value import (load_model, load_tok, _a_ids, T1Env, state_text,
                       ACTIONS)
from .train_t3_grpo import batch_logits, idx4_tensor


def state_text_chunk(rec, path, chunk):
    """在 state_text 基础上,每 chunk 步插入 `[重规划]` 提示行。

    只在 path 长度是 chunk 的倍数时插入,且不在最后一行后插。
    """
    txt = state_text(rec, path)
    if not path or len(path) % chunk != 0:
        return txt
    return txt + "[重规划] 当前位置已更新,请重新判断下一步方向。\n"


def eval_chunked(model, tok, aid, pool, device, chunk=5):
    """按块贪心解码:块内逐动作,块末插入重规划提示。"""
    was_training = model.training
    model.eval()
    envs = [T1Env(r["params"]) for r in pool]
    states = [e.init_state() for e in envs]
    paths = [[] for _ in pool]
    topts = [e.bfs(s) for e, s in zip(envs, states)]
    oks = [0] * len(pool)
    ents, opts = [], []
    i4 = idx4_tensor(aid, device)
    active = [i for i in range(len(pool)) if topts[i] is not None]
    maxT = max((topts[i] or 0) + 8 for i in active) if active else 0
    for _t in range(maxT):
        batch = []
        for i in active:
            e, s, L = envs[i], states[i], len(paths[i])
            if L >= topts[i] or not e.legal(s):
                oks[i] = int(e.is_goal(s) and L == topts[i])
                continue
            batch.append(i)
        active = batch
        if not batch:
            break
        texts = [state_text_chunk(pool[i], paths[i], chunk)
                 + f"第{len(paths[i]) + 1}步: " for i in batch]
        with torch.no_grad():
            lg = batch_logits(model, tok, texts, device)
            p4 = torch.softmax(lg[:, i4], -1)
        for b, i in enumerate(batch):
            e, s = envs[i], states[i]
            legal = e.legal(s)
            pv = {a: float(p4[b, k]) for k, a in enumerate(ACTIONS)}
            top = max(legal, key=lambda a: pv[a])
            import math
            ents.append(-sum(pv[a] * math.log(pv[a] + 1e-12) for a in legal))
            dcur = e.bfs(s)
            opt = 0
            if dcur is not None:
                for a in legal:
                    d2 = e.bfs(e.step(s, a))
                    if d2 is not None and d2 == dcur - 1 and a == top:
                        opt = 1
            opts.append(opt)
            s2 = e.step(s, top)
            states[i] = s2
            paths[i].append((top, s2))
    n_ok = sum(oks)
    if was_training:
        model.train()
    return {"success": round(n_ok / len(pool), 4), "n_ok": n_ok,
            "top1_opt": round(sum(opts) / max(len(opts), 1), 4),
            "entropy": round(sum(ents) / max(len(ents), 1), 4),
            "n_steps": len(ents), "n": len(pool),
            "chunk": chunk}


SPECS = [
    ("ood_len", "data/pilot_v8"),
    ("ood_len2", "data/ood_len2"),
    ("ood_len3", "data/ood_len3"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = load_model(args.root, args.seed, "F0", args.device)
    tok = load_tok()
    aid = _a_ids(tok)
    out = {"root": args.root, "seed": args.seed, "chunk": args.chunk,
           "note": "块间只插入重规划提示,不做 oracle 重算(纯模型能力线)",
           "rows": []}
    for split, data in SPECS:
        path = os.path.join(data, "samples.jsonl")
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        pool = [r for r in recs
                if r["split_role"] == split and r["family"] == "T1"]
        if not pool:
            print(f"[chunk] skip {split} (n=0)", flush=True)
            continue
        r = eval_chunked(m, tok, aid, pool, args.device, args.chunk)
        r["split"] = split
        out["rows"].append(r)
        print(f"[chunk] {split}: {r}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[chunk] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
