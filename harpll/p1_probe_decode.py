# -*- coding: utf-8 -*-
"""P1 v2:探针引导解码(批量前向 + 逐题增量日志,修复 v1 两缺陷:
进度不可见 + 逐条前向太慢)。零训练,复用 B0@seed1 LoRA。

条件(T2-ood 12 条):
  G0      贪心对照(1 前向/步)
  P-top3  每步 top-3 候选按探针分数重排(3 前向/步,批量)
  P-top5  同上 top-5(5 前向/步,批量)
预注册判读:P 任一条件 > G0 +2 题(≥5/12)→「解码端可用」假设存活。
用法: python -m harpll.p1_probe_decode
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

from .o1_gate2 import inject_lora, HF_DIR, ANS_MARK
from . import pilot as cpu_pilot
from .vk_eval import _z2_label

CKPT = "out/o1_matrix_v1/seed20261113/B0/B0_lora.pt"
DATA = "out/pilot_v2/samples.jsonl"
LAM = 1.0
MAX_NEW = 40


def load_model():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.float32)
    sd = torch.load(CKPT, map_location="cpu")
    inject_lora(m)
    msd = dict(m.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v)
    m.eval()
    return m, tok


def train_probe(m, tok, recs, fam):
    pool = [r for r in recs if r["family"] == fam
            and r["split_role"] in ("iid_val", "iid_test")]
    X, y = [], []
    for r in pool:
        ids = tok(r["views"]["nl"] + ANS_MARK)["input_ids"][-420:]
        with torch.no_grad():
            h = m.model(input_ids=torch.tensor([ids])).last_hidden_state
        X.append(h[0, -1].numpy().astype(np.float32))
        y.append(_z2_label(r))
    X, y = np.stack(X), np.array(y)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xn = (X - mu) / sd
    nc = int(max(y)) + 1
    Y = np.zeros((len(y), nc), np.float32)
    Y[np.arange(len(y)), y] = 1.0
    W = np.linalg.solve(Xn.T @ Xn + np.eye(Xn.shape[1]), Xn.T @ Y)
    acc = float((np.argmax(Xn @ W, 1) == y).mean())
    print(f"[probe] {fam}.Z2 iid acc={acc:.3f} nc={nc} n={len(y)}", flush=True)
    return W, mu, sd, nc


@torch.no_grad()
def step_candidates(m, ids_list):
    """批量前向一组前缀,返回每条的 last hidden + logits。"""
    T = max(len(x) for x in ids_list)
    pad = 0
    ids = torch.full((len(ids_list), T), pad, dtype=torch.long)
    att = torch.zeros(len(ids_list), T, dtype=torch.long)
    for i, s in enumerate(ids_list):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    out = m.model(input_ids=ids, attention_mask=att).last_hidden_state
    hs, ls = [], []
    for i, s in enumerate(ids_list):
        hs.append(out[i, len(s) - 1].numpy().astype(np.float32))
        ls.append(m.lm_head(out[i, len(s) - 1]))
    return hs, ls


def gen_guided(m, tok, rec, W, mu, sd, nc, top_k):
    ids = tok(rec["views"]["nl"] + ANS_MARK)["input_ids"][-420:]
    eos = tok.eos_token_id
    for _ in range(MAX_NEW):
        hs, ls = step_candidates(m, [ids])
        logits = ls[0]
        if top_k <= 1:
            nxt = int(logits.argmax())
        else:
            cand = torch.topk(logits, top_k).indices.tolist()
            ext = [ids + [c] for c in cand]
            hs2, _ = step_candidates(m, ext)
            best, bs = None, -1e9
            for c, hv in zip(cand, hs2):
                zv = float((((hv - mu) / sd) @ W).max())
                sc = LAM * zv + float(logits[c]) / 10.0
                if sc > bs:
                    bs, best = sc, c
            nxt = int(best)
        if nxt == eos:
            break
        ids = ids + [nxt]
    return tok.decode(ids).split(ANS_MARK)[-1].split("</s>")[0]


def main():
    m, tok = load_model()
    recs = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    res = {"meta": {"ckpt": CKPT, "lam": LAM, "max_new": MAX_NEW,
                    "note": "P1 v2 batched, incremental log"}}
    out_path = "out/p1_probe_decode.json"
    for fam in ("T2",):
        W, mu, sd, nc = train_probe(m, tok, recs, fam)
        pool = [r for r in recs if r["family"] == fam
                and r["split_role"] == "ood_comp"]
        for name, tk in (("G0_greedy", 1), ("P_top3", 3), ("P_top5", 5)):
            t0, ok, detail = time.time(), 0, []
            for i, r in enumerate(pool):
                gen = gen_guided(m, tok, r, W, mu, sd, nc, tk)
                good = bool(cpu_pilot.verify_answer(
                    r, cpu_pilot.parse_answer(fam, gen)))
                ok += int(good)
                detail.append(int(good))
                print(f"[{fam}|{name}] {i+1}/{len(pool)} "
                      f"{'OK ' if good else 'MISS'} cum={ok}/{i+1} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            res[f"{fam}.{name}"] = {"n": len(pool), "ok": ok,
                                    "success": round(ok / len(pool), 3),
                                    "detail": detail}
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved →", out_path, flush=True)


if __name__ == "__main__":
    main()
