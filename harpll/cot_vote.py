# -*- coding: utf-8 -*-
"""自一致性投票(v5 第一梯队 #2):F0@2502 checkpoint 上 ood/cf 的多数票 vs 贪心。

背景:smallmodel-lab "投票无效"结论只在直接答案格式下成立;CoT 解锁后未复测。
协议:每题采样 k 次(temp/top_p 固定),解析成规范答案后多数票;与贪心逐题配对
  (贪心基线读 o1_triage 落盘的 generations.jsonl,同 ckpt 同协议)。
指标:vote_acc / greedy_acc / pass@k(k 内任一对)/ 一致率;投票对贪心的
  翻转按 triage 类别交叉(A/B/C 各有多少被救回);合并计数 Fisher 双侧
  (超几何 sum-of-probabilities,与 cot_compare 同款,无 scipy 依赖)。
纪律:投票是随机过程,三种子各自独立采样;判读以合并计数+逐种子方向为准。

用法(VPS):
  python -m harpll.cot_vote --root out_v5 --data data/pilot_v5 --cond F0 \
      --greedy-root out_v5_triage --seeds 20261113,20261114,20261115 \
      --splits ood_comp,counterfactual --k 8 --temperature 0.8 --top-p 0.95 \
      --batch 16 --device cuda
冒烟:
  ... --limit 6 --k 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter


def fisher_two_sided(a, b, c, d):
    """超几何 sum-of-probabilities 双侧(cot_compare 口径)。"""
    n = a + b + c + d
    r1, c1 = a + b, a + c

    def pk(k):
        return math.exp(math.lgamma(r1 + 1) + math.lgamma(n - r1 + 1)
                        + math.lgamma(c1 + 1) + math.lgamma(n - c1 + 1)
                        - math.lgamma(n + 1) - math.lgamma(k + 1)
                        - math.lgamma(r1 - k + 1) - math.lgamma(c1 - k + 1)
                        - math.lgamma(n - c1 - r1 + k + 1))

    p0 = pk(a)
    lo, hi = max(0, c1 - (n - r1)), min(r1, c1)
    return sum(pk(k) for k in range(lo, hi + 1) if pk(k) <= p0 * (1 + 1e-9))


def sample_texts(m, tok, recs, k, max_new, device, fmt="cot", batch=16,
                 temperature=0.8, top_p=0.95, seed=0):
    """每条 rec 采 k 个样本 → [(rec, [gen_str]*k)]。左 PAD 批量;
    分块前按块序号播种(同硬件同批次确定性)。"""
    import torch
    from .o1_cot import _mk_prompt
    eos = tok.eos_token_id
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    old_side = tok.padding_side
    tok.padding_side = "left"
    m.eval()
    prompts = [_mk_prompt(r, fmt) for r in recs]
    items = [(i, j) for i in range(len(recs)) for j in range(k)]
    outs = [[None] * k for _ in recs]
    try:
        for b0 in range(0, len(items), batch):
            torch.manual_seed(seed * 100000 + b0)
            chunk = items[b0:b0 + batch]
            enc = tok([prompts[i] for i, _ in chunk], padding=True,
                      return_tensors="pt")
            ids = enc["input_ids"].to(device)
            att = enc["attention_mask"].to(device)
            width = ids.shape[1]
            g = m.generate(input_ids=ids, attention_mask=att,
                           max_new_tokens=max_new, do_sample=True,
                           temperature=temperature, top_p=top_p,
                           eos_token_id=eos, pad_token_id=eos)
            g = g[:, width:].tolist()
            for j, (i, rep) in enumerate(chunk):
                row = g[j]
                if eos in row:
                    row = row[:row.index(eos)]
                gen = tok.decode([t for t in row if t != eos])
                outs[i][rep] = gen.split("<|endoftext|>")[0]
    finally:
        tok.padding_side = old_side
    return outs


def ans_key(parsed):
    return json.dumps(parsed, sort_keys=True, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="含 seed*/{cond}/{cond}_lora.pt 的目录")
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--data", default="data/pilot_v5")
    ap.add_argument("--greedy-root", required=True,
                    help="o1_triage 输出目录(读 seed*/generations.jsonl "
                         "作贪心基线+triage 类别)")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--seeds", default="20261113,20261114,20261115")
    ap.add_argument("--splits", default="ood_comp,counterfactual")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--limit", type=int, default=0,
                    help="每 split 只取前 N 条(冒烟用;0=全量)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .o1_gate2 import inject_lora, HF_DIR
    from .o1_cot import COND_FMT, eval_splits
    from . import pilot as cpu_pilot

    fmt = COND_FMT[args.cond]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    out_root = args.out_root or (args.root.rstrip("/\\") + "_vote")
    os.makedirs(out_root, exist_ok=True)
    splits = eval_splits(args.data)
    grand = {}
    for seed_s in args.seeds.split(","):
        seed = int(seed_s)
        ckpt = os.path.join(args.root, f"seed{seed}", args.cond,
                            f"{args.cond}_lora.pt")
        gpath = os.path.join(args.greedy_root, f"seed{seed}",
                             "generations.jsonl")
        greedy = {}
        for l in open(gpath, encoding="utf-8"):
            x = json.loads(l)
            greedy[(x["split"], x["sample_id"])] = x
        out_dir = os.path.join(out_root, f"seed{seed}")
        os.makedirs(out_dir, exist_ok=True)
        print(f"[vote] seed{seed} ← {ckpt}  greedy ← {gpath}", flush=True)
        m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
        m.eval()
        inject_lora(m)
        sd = torch.load(ckpt, map_location="cpu")
        msd = dict(m.named_parameters())
        with torch.no_grad():
            for kk, v in sd.items():
                if kk in msd:
                    msd[kk].copy_(v.to(msd[kk].dtype))
        m = m.to(device)

        rows = []
        for sp in args.splits.split(","):
            pool = splits[sp]
            if args.limit:
                pool = pool[:args.limit]
            # 贪心生成协议对齐:与 triage 同款(fmt/max_new),直接读落盘
            for r, gens in zip(pool, sample_texts(
                    m, tok, pool, args.k, args.max_new, device, fmt=fmt,
                    batch=args.batch, temperature=args.temperature,
                    top_p=args.top_p, seed=seed)):
                g = greedy.get((sp, r["sample_id"]))
                assert g is not None, \
                    f"贪心基线缺 ({sp},{r['sample_id']})——先跑 o1_triage"
                cand = {}  # key -> [count, parsed, n_correct]
                n_correct_reps = 0
                for gen in gens:
                    ans_txt = gen.split("答案")[-1].lstrip("：: ")
                    parsed = cpu_pilot.parse_answer(r["family"], ans_txt)
                    if parsed is None or (isinstance(parsed, list)
                                          and not parsed):
                        continue
                    key = ans_key(parsed)
                    e = cand.setdefault(key, [0, parsed, 0])
                    e[0] += 1
                    if cpu_pilot.verify_answer(r, parsed):
                        e[2] += 1
                        n_correct_reps += 1
                if cand:
                    keys = sorted(cand, key=lambda k: (-cand[k][0], k))
                    win_key = keys[0]
                    tie = len(keys) > 1 and \
                        cand[keys[1]][0] == cand[keys[0]][0]
                    vote_ok = cand[win_key][2] > 0
                else:
                    win_key, tie, vote_ok = None, False, False
                rows.append({
                    "seed": seed, "split": sp,
                    "sample_id": r["sample_id"], "family": r["family"],
                    "greedy_ok": bool(g["ok"]),
                    "greedy_cat": g.get("category", "-"),
                    "greedy_sub": g.get("subtype", ""),
                    "vote_ok": vote_ok, "vote_key": win_key,
                    "n_valid": sum(c[0] for c in cand.values()),
                    "n_correct_reps": n_correct_reps,
                    "passk": n_correct_reps > 0,
                    "n_cand": len(cand), "top_count": cand[win_key][0]
                    if win_key else 0, "tie": tie})

        # 逐 split 汇总
        seed_sum = {}
        for sp in args.splits.split(","):
            rs = [x for x in rows if x["split"] == sp]
            if not rs:
                continue
            gok = sum(x["greedy_ok"] for x in rs)
            vok = sum(x["vote_ok"] for x in rs)
            pk = sum(x["passk"] for x in rs)
            n = len(rs)
            seed_sum[sp] = {
                "n": n, "greedy": gok, "vote": vok, "pass@k": pk,
                "fisher_vote_vs_greedy": fisher_two_sided(
                    vok, n - vok, gok, n - gok),
                "fixed(wrong→right)": sum(not x["greedy_ok"]
                                          and x["vote_ok"] for x in rs),
                "broken(right→wrong)": sum(x["greedy_ok"]
                                           and not x["vote_ok"] for x in rs),
                "by_family": {
                    f: {"n": sum(x["family"] == f for x in rs),
                        "greedy": sum(x["family"] == f and x["greedy_ok"]
                                      for x in rs),
                        "vote": sum(x["family"] == f and x["vote_ok"]
                                    for x in rs),
                        "pass@k": sum(x["family"] == f and x["passk"]
                                      for x in rs)}
                    for f in ("T1", "T2", "T4")}}
        # triage 类别 × 投票结果交叉(错题救回率)
        flip = {}
        for x in rows:
            if x["greedy_ok"]:
                continue
            k2 = f"{x['greedy_cat']}|{x['greedy_sub']}"
            e = flip.setdefault(k2, {"n": 0, "vote_ok": 0, "passk": 0})
            e["n"] += 1
            e["vote_ok"] += x["vote_ok"]
            e["passk"] += x["passk"]
        with open(os.path.join(out_dir, "vote_rows.jsonl"), "w",
                  encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False, default=str)
                        + "\n")
        grand[seed] = {"splits": seed_sum, "wrong_rescue": flip}
        print(f"[vote] seed{seed}: "
              + json.dumps({sp: f"{v['greedy']}→{v['vote']} "
                            f"(pass@k {v['pass@k']}, +{v['fixed(wrong→right)']}"
                            f"/-{v['broken(right→wrong)']})"
                            for sp, v in seed_sum.items()},
                           ensure_ascii=False), flush=True)
        del m
        if device == "cuda":
            torch.cuda.empty_cache()

    # 三种子合并
    tot = {}
    for sp in args.splits.split(","):
        g = sum(grand[s]["splits"].get(sp, {}).get("greedy", 0)
                for s in grand)
        v = sum(grand[s]["splits"].get(sp, {}).get("vote", 0) for s in grand)
        p = sum(grand[s]["splits"].get(sp, {}).get("pass@k", 0)
                for s in grand)
        n = sum(grand[s]["splits"].get(sp, {}).get("n", 0) for s in grand)
        if n:
            tot[sp] = {"n": n, "greedy": g, "vote": v, "pass@k": p,
                       "fisher_vote_vs_greedy": fisher_two_sided(
                           v, n - v, g, n - g)}
    summary = {"args": {k: getattr(args, k) for k in
                        ("cond", "k", "temperature", "top_p", "max_new",
                         "splits", "data")},
               "per_seed": grand, "merged": tot}
    with open(os.path.join(out_root, "vote_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print("[vote] 合并: " + json.dumps(tot, ensure_ascii=False), flush=True)
    print(f"[vote] 完成 → {out_root}", flush=True)


if __name__ == "__main__":
    main()
