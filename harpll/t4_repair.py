# -*- coding: utf-8 -*-
"""B1+B2：T4 步级验证器修复（PREREG §10.9，VerMCTS 式）。

B1 诊断: 每题 64 采样 @mn448, 逐样本与 oracle cot_lines 逐行规范化比对,
         求最长正确前缀 L / T_gold。
B2 修复: 取 L>=2 的样本中 L 最大的 K=2 条, 各自从 oracle 前缀续生成
         M=8 次; 任一续写 exact 正确 -> 该题修复。

用法(VPS):
  python -m harpll.t4_repair --seed 20261113 --pool t4comp \
      --out out_t4repair/t4comp_s20261113.json
"""
import argparse
import json
import os

import torch

from .o1_gate2 import inject_lora, HF_DIR
from .o1_cot import _mk_prompt, cot_lines, STEPS_MARK
from . import pilot as cpu_pilot
from .passk import sample_problem

POOLS = {"t4comp": ("ood_comp", "T4"), "t4cf": ("counterfactual", "T4")}


def norm(s):
    return "".join(s.split())


def gen_steps(text, n_gold):
    out = []
    for line in text.split("\n"):
        if line.strip().startswith("第") and "步" in line:
            out.append(norm(line))
            if len(out) >= n_gold + 4:  # 允许少量多余行, 防越界
                break
    return out


def longest_prefix(steps, oracle, T):
    L = 0
    for a, b in zip(steps[:T], oracle):
        if a == b:
            L += 1
        else:
            break
    return L


def verify(rec, tok, ids, eos):
    g = tok.decode([t for t in ids if t != eos])
    g = g.split("<|endoftext|>")[0]
    ans = g.split("答案")[-1].lstrip("：: ")
    return bool(cpu_pilot.verify_answer(
        rec, cpu_pilot.parse_answer(rec["family"], ans)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--root", default="out_v8")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pool", choices=list(POOLS), default="t4comp")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=448)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--repairs", type=int, default=8)
    ap.add_argument("--prefix-samples", type=int, default=2)
    ap.add_argument("--min-len", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0,
                    help="只取前 N 题(0=全量; smoke 用)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[t4rep] seed{args.seed} pool={args.pool} k={args.k} "
          f"mn={args.max_new}", flush=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    eos = tok.eos_token_id
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    sp, fam = POOLS[args.pool]
    pool = [r for r in recs
            if r["split_role"] == sp and r["family"] == fam]
    if args.limit:
        pool = pool[:args.limit]
    print(f"[t4rep] 池 {args.pool}: {len(pool)} 题", flush=True)

    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.eval()
    inject_lora(m, r=args.lora_rank)
    sd = torch.load(os.path.join(args.root, f"seed{args.seed}", "F0",
                                 "F0_lora.pt"), map_location="cpu")
    msd = dict(m.named_parameters())
    hit = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
                hit += 1
    print(f"[t4rep] 装载 {hit}/{len(sd)}", flush=True)
    m = m.to(device)

    per = []
    for pi, r in enumerate(pool):
        oracle_lines = cot_lines(r)          # [] => unreachable
        if not oracle_lines:
            per.append({"sample_id": r["sample_id"], "T_gold": 0,
                        "c_exact": 0, "max_L": 0, "L_fail": [],
                        "repaired_ok": False, "repair_only": False,
                        "note": "unreachable"})
            continue
        oracle = [norm(x) for x in oracle_lines]
        T = len(oracle)
        gens = sample_problem(m, tok, _mk_prompt(r, "cot"), args.k,
                              args.max_new, device, args.gen_batch,
                              args.seed * 100003 + pi)
        c_exact = 0
        recs_L = []           # (L, idx)
        L_fail = []
        for gi, ids in enumerate(gens):
            ok = verify(r, tok, ids, eos)
            g = tok.decode([t for t in ids if t != eos]
                           ).split("<|endoftext|>")[0]
            steps = gen_steps(g, T)
            L = longest_prefix(steps, oracle, T)
            c_exact += int(ok)
            recs_L.append((L, gi))
            if not ok:
                L_fail.append(L)
        # B2: 已 exact 正确的题不修复; 否则取 L>=min_len 的前 K 条样本续写
        cand = [] if c_exact > 0 else sorted(
            [x for x in recs_L if x[0] >= args.min_len],
            reverse=True)[:args.prefix_samples]
        repaired = False
        n_attempt = 0
        for L, gi in cand:
            if L >= T:
                L = T - 1
            prompt = (r["views"]["nl"] + STEPS_MARK
                      + "\n".join(oracle_lines[:L]) + "\n")
            reps = sample_problem(m, tok, prompt, args.repairs,
                                  args.max_new, device, args.gen_batch,
                                  args.seed * 7919 + pi * 13 + gi)
            n_attempt += len(reps)
            for ids in reps:
                if verify(r, tok, ids, eos):
                    repaired = True
                    break
            if repaired:
                break
        per.append({"sample_id": r["sample_id"], "T_gold": T,
                    "c_exact": c_exact,
                    "max_L": max(x[0] for x in recs_L),
                    "L_fail": L_fail,
                    "n_repair_attempt": n_attempt,
                    "repaired_ok": bool(repaired and c_exact == 0),
                    "repair_only": bool(repaired and c_exact == 0)})
        print(f"[t4rep] {pi+1}/{len(pool)} {r['sample_id']}: "
              f"c={c_exact}/{args.k} maxL={per[-1]['max_L']}/{T} "
              f"repaired={per[-1]['repaired_ok']}", flush=True)

    orig = sum(1 for x in per if x["c_exact"] > 0)
    rep = sum(1 for x in per if x["repair_only"])
    union = sum(1 for x in per
                if x["c_exact"] > 0 or x["repaired_ok"])
    out = {"seed": args.seed, "pool": args.pool, "k": args.k,
           "max_new": args.max_new, "n_problems": len(pool),
           "orig_solved": orig, "repair_only": rep, "solved_union": union,
           "problems": per}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[t4rep] == seed{args.seed} {args.pool}: orig {orig}/"
          f"{len(pool)} + repair_only {rep} = union {union}/{len(pool)}",
          flush=True)


if __name__ == "__main__":
    main()
