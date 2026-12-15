# -*- coding: utf-8 -*-
"""Stage 1a:环境 BFS 前缀回溯(T1,零训练、无 gold 路径)。

流程:
  1) 每题采样 K 条;答案行或"步骤全程最优"(BFS 距离一致)任一成立即成功
  2) 失败样本取最长合法最优前缀 L>=min_pref 的前 P 条,用模型自己的
     步骤行作为 prompt 续写 C 条
  3) 任一条成功即该题修复

判据(预注册草案): 最终成功 ≥43/50;报告模型调用数与 strict/step 两口径。

用法(VPS):
  python -m harpll.s1a_bfs --seed 20261113 --k 8 --cont 8 \
      --out out_s1a/s1a_s13.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from .o1_gate2 import HF_DIR
from .o1_cot import _mk_prompt, STEPS_MARK
from .passk import load_model
from .s0_diag import (bfs_dist, parse_t1, sample_problem_temp, decode,
                      verify_text, STEP_RE)


def step_lines(text):
    return [l for l in text.split("\n") if STEP_RE.search(l)]


def eval_text(rec, text, params, dist, topt):
    strict = verify_text(rec, text)
    n, bad, pref, why = parse_t1(text, params, dist, topt)
    step_ok = (bad == 0 and n >= topt)
    return strict, step_ok, n, bad, pref, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--k", type=int, default=8, help="每题初始采样数")
    ap.add_argument("--cont", type=int, default=8, help="每个前缀续写数")
    ap.add_argument("--prefixes", type=int, default=2, help="最多修几个前缀")
    ap.add_argument("--min-pref", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=640)
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    eos = tok.eos_token_id
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs
            if r["split_role"] == "ood_len" and r["family"] == "T1"]
    if args.limit:
        pool = pool[:args.limit]
    print(f"[s1a] seed={args.seed} pool={len(pool)} k={args.k} "
          f"cont={args.cont} prefixes={args.prefixes}", flush=True)

    m = load_model("v8", args.lora_rank, device, args.seed)
    per = []
    t00 = time.time()
    for pi, r in enumerate(pool):
        params = r["params"]
        dist, topt = bfs_dist(params)
        prompt = _mk_prompt(r, "cot")
        gens = sample_problem_temp(
            m, tok, prompt, args.k, args.max_new, device, args.gen_batch,
            args.seed * 100003 + pi * 31, 1.0)
        recs_s = []
        for gi, ids in enumerate(gens):
            g = decode(tok, ids, eos)
            strict, step_ok, n, bad, pref, why = eval_text(
                r, g, params, dist, topt)
            recs_s.append({"gi": gi, "g": g, "strict": int(strict),
                           "step": int(step_ok), "n": n, "bad": bad,
                           "pref": pref, "why": why})
        init_ok = any(x["strict"] or x["step"] for x in recs_s)
        cands = sorted(
            [x for x in recs_s
             if not (x["strict"] or x["step"]) and x["pref"] >= args.min_pref],
            key=lambda x: -x["pref"])[:args.prefixes]
        repaired = False
        attempts = 0
        used = []
        for c in cands:
            lines = step_lines(c["g"])[:c["pref"]]
            if len(lines) < args.min_pref:
                continue
            p2 = (r["views"]["nl"] + STEPS_MARK
                  + "\n".join(lines) + "\n")
            reps = sample_problem_temp(
                m, tok, p2, args.cont, args.max_new, device, args.gen_batch,
                args.seed * 7919 + pi * 13 + c["gi"], 1.0)
            attempts += len(reps)
            used.append(len(lines))
            for ids2 in reps:
                g2 = decode(tok, ids2, eos)
                s2, st2, _, _, pref2, _ = eval_text(r, g2, params, dist, topt)
                if s2 or st2:
                    repaired = True
                    break
            if repaired:
                break
        per.append({
            "sample_id": r["sample_id"], "T_opt": topt,
            "init_strict": int(any(x["strict"] for x in recs_s)),
            "init_step": int(any(x["step"] for x in recs_s)),
            "init_ok": int(init_ok),
            "repaired_only": int(repaired and not init_ok),
            "final_ok": int(init_ok or repaired),
            "max_pref": max((x["pref"] for x in recs_s), default=0),
            "cont_attempts": attempts, "prefix_lens": used,
            "n_fail_samples": sum(1 for x in recs_s
                                  if not (x["strict"] or x["step"])),
            "samples": [{k: x[k] for k in
                         ("strict", "step", "n", "bad", "pref", "why")}
                        for x in recs_s],
        })
        print(f"[s1a] {pi+1}/{len(pool)} {r['sample_id']}: "
              f"init={int(init_ok)} repaired={int(repaired)} "
              f"({time.time()-t00:.0f}s)", flush=True)
        del gens
        torch.cuda.empty_cache()

    def cnt(key):
        return sum(p[key] for p in per)

    out = {
        "seed": args.seed, "k": args.k, "cont": args.cont,
        "prefixes": args.prefixes, "min_pref": args.min_pref,
        "n_problems": len(per),
        "init_strict": cnt("init_strict"), "init_step": cnt("init_step"),
        "init_ok": cnt("init_ok"), "repaired_only": cnt("repaired_only"),
        "final_ok": cnt("final_ok"),
        "mean_cont_attempts": round(
            sum(p["cont_attempts"] for p in per) / len(per), 2),
        "problems": per,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[s1a] == seed{args.seed}: init strict/step/ok="
          f"{out['init_strict']}/{out['init_step']}/{out['init_ok']}, "
          f"repaired_only={out['repaired_only']}, "
          f"final={out['final_ok']}/{out['n_problems']}, "
          f"mean_cont={out['mean_cont_attempts']}", flush=True)


if __name__ == "__main__":
    main()
