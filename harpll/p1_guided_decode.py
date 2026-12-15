# -*- coding: utf-8 -*-
"""P1 小实验:探针/验证引导解码(零训练,复用 B0@seed1 LoRA)。

假设(HYPOTHESIS-AUDIT-v1 §4-P1):结构信息已在 hidden 中(审计 E1/E2),
瓶颈在"解码时未使用"。干预解码而非表示:
  G0 贪心基线(= B0 eval 口径)
  G1 self-consistency:温度采样 k 条,parse 成功者多数票
  G2 verifier rerank(best-of-k):采样 k 条,verify_answer 首个通过者
  G3 constraint rerank:采样 k 条按"约束违反数"升序(不需要 gold),
     违反数 = verify 失败时按 reason 计 1,成功计 0;平票取采样序
评测:T2 ood_comp 12 条(iid_test 12 条作 sanity),报逐策略成功率。
用法: python -m harpll.p1_guided_decode --out out/p1_guided.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np
import torch

from .o1_gate2 import inject_lora, HF_DIR, ANS_MARK
from . import pilot as cpu_pilot
from . import t2_transfer
from .vk_pilot import VIEWS


def load_model(ckpt):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.float32)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu")
        inject_lora(m)
        msd = dict(m.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                if k in msd:
                    msd[k].copy_(v)
    m.eval()
    return m, tok


@torch.no_grad()
def gen_greedy(m, tok, ids, max_new=40):
    cur = list(ids)
    for _ in range(max_new):
        lg = m(input_ids=torch.tensor([cur])).logits
        nxt = int(lg[0, -1].argmax())
        if nxt == tok.eos_token_id:
            break
        cur = cur + [nxt]
    return tok.decode(cur).split(ANS_MARK)[-1].split("</s>")[0]


@torch.no_grad()
def gen_sample(m, tok, ids, k=8, temp=0.8, max_new=40, seed=0):
    """温度采样 k 条(独立序列,共享 prompt 前向由 HF 逐条处理——n 小可接受)。"""
    g = torch.Generator().manual_seed(seed)
    outs = []
    for _ in range(k):
        cur = list(ids)
        for _ in range(max_new):
            lg = m(input_ids=torch.tensor([cur])).logits[0, -1] / temp
            probs = torch.softmax(lg, -1)
            nxt = int(torch.multinomial(probs, 1, generator=g))
            if nxt == tok.eos_token_id:
                break
            cur = cur + [nxt]
        outs.append(tok.decode(cur).split(ANS_MARK)[-1].split("</s>")[0])
    return outs


def constraint_score(rec, gen):
    """G3:无需 gold 的约束违反分(越低越好)。T2=verify reason 映射;其他族退化 0/1。"""
    cand = cpu_pilot.parse_answer(rec["family"], gen)
    if cand == "IMPOSSIBLE":
        return 0 if rec["answer"].get("unreachable") else 2
    if not isinstance(cand, list):
        return 3
    v = t2_transfer.verify(rec["params"], cand)
    if v["ok"]:
        return 0
    return {"insufficient": 1, "over_capacity": 1, "rule": 1}.get(v.get("reason"), 2)


def eval_strategy(m, tok, recs, strat, k=8, temp=0.8, seed=0):
    ok = 0
    detail = []
    for i, r in enumerate(recs):
        ids = tok(r["views"]["nl"] + ANS_MARK)["input_ids"][-420:]
        if strat == "G0":
            gens = [gen_greedy(m, tok, ids)]
        else:
            gens = gen_sample(m, tok, ids, k=k, temp=temp, seed=seed + i)
        if strat == "G1":
            parsed = [cpu_pilot.parse_answer("T2", g) for g in gens]
            valid = [p for p in parsed if isinstance(p, list)]
            pick = Counter(map(str, valid)).most_common(1)[0][0] if valid \
                else gens[0]
            cand = eval(pick) if pick.startswith("[") else pick
        elif strat == "G2":
            cand = "IMPOSSIBLE"
            for g in gens:
                c = cpu_pilot.parse_answer("T2", g)
                if isinstance(c, list) and t2_transfer.verify(r["params"], c)["ok"]:
                    cand = c
                    break
        elif strat == "G3":
            scored = [(constraint_score(r, g), j) for j, g in enumerate(gens)]
            scored.sort()
            cand = cpu_pilot.parse_answer("T2", gens[scored[0][1]])
        else:
            cand = cpu_pilot.parse_answer("T2", gens[0])
        hit = cpu_pilot.verify_answer(r, cand)
        ok += int(hit)
        detail.append({"sample_id": r["sample_id"], "ok": bool(hit)})
    return {"n": len(recs), "success": round(ok / len(recs), 4),
            "detail": detail}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/o1_matrix_v1/seed20261113/B0/B0_lora.pt")
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--families", default="T2")
    ap.add_argument("--splits", default="ood_comp,iid_test")
    ap.add_argument("--out", default="out/p1_guided.json")
    args = ap.parse_args(argv)

    m, tok = load_model(args.ckpt)
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    res = {}
    for fam in args.families.split(","):
        for sp in args.splits.split(","):
            pool = [r for r in recs if r["family"] == fam and r["split_role"] == sp]
            if not pool:
                continue
            for strat in ("G0", "G1", "G2", "G3"):
                r = eval_strategy(m, tok, pool, strat, k=args.k,
                                  temp=args.temp, seed=20261116)
                res[f"{fam}.{sp}.{strat}"] = r
                print(f"[{fam}.{sp}] {strat}: {r['success']:.3f} "
                      f"({sum(d['ok'] for d in r['detail'])}/{r['n']})",
                      flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"k": args.k, "temp": args.temp, "ckpt": args.ckpt,
                   "results": res}, f, ensure_ascii=False, indent=2)
    print("→", args.out)


if __name__ == "__main__":
    main()
