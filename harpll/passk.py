# -*- coding: utf-8 -*-
"""E0: pass@k 交叉诊断采样(PREREGISTRATION-v5.md §10.1, 2026-11-23 冻结)。

对单个 checkpoint 的冻结 split 池,每题 T=1.0 纯采样 k 条,精确验证,
无偏估计 pass@k = 1 - C(n-c,k)/C(n,k) (Chen et al. 2021)。

协议分离(§10.1 冻结): 全部数字标 pass@k(T=1.0),temperature=1.0/top_p=1.0/
top_k=0 纯采样;与贪心协议数字(120/150 等)不可直接比较。

池(§10.1 冻结, 160 题唯一行):
  ood_len = ood_len∩T1 (50, max_new 640)   comp = ood_comp 全族 (48)
  cf      = counterfactual 全族 (24)        iid  = iid_test 全族 (38)
  t4comp  = comp 池内 T4 子集(同一次采样分开报告, 20)

用法(VPS, 三 ckpt 各一次):
  python -m harpll.passk --ckpt-name base --out out_e0/passk_base.json
  python -m harpll.passk --ckpt-name v8   --out out_e0/passk_v8.json
  python -m harpll.passk --ckpt-name d_cur --out out_e0/passk_d_cur.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from .o1_gate2 import inject_lora, HF_DIR

POOL_SPEC = {
    # 名: (split_role, family 过滤 None=全族, max_new)
    "ood_len": ("ood_len", "T1", 640),
    "comp": ("ood_comp", None, 220),
    "cf": ("counterfactual", None, 220),
    "iid": ("iid_test", None, 220),
    # §10.7 T4 路由 best-of-N 协议池
    "t4comp": ("ood_comp", "T4", 220),
    "t4cf": ("counterfactual", "T4", 220),
    # 深带(41-50)池:2026-12-03 实验 6 新增。路径最长(mean 43.1),
    # 生成预算需覆盖 L + 余量;沿用 ood_len 的 640 实测足够。
    "ood_len3": ("ood_len3", "T1", 640),
}
KS = [1, 2, 4, 8, 16, 32, 64]


def pass_at_k(n: int, c: int, k: int) -> float:
    """无偏 pass@k: 1 - C(n-c,k)/C(n,k); c=0 -> 0; k>n 时 comb=0 -> 1。"""
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def load_model(ckpt_name: str, rank: int, device: str, seed: int = 20261113):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.eval()
    if ckpt_name != "base":
        root = {"v8": "out_v8", "d_cur": "out_d_cur"}.get(ckpt_name, ckpt_name)
        ckpt = os.path.join(root, f"seed{seed}", "F0", "F0_lora.pt")
        inject_lora(m, r=rank)
        sd = torch.load(ckpt, map_location="cpu")
        msd = dict(m.named_parameters())
        hit = 0
        with torch.no_grad():
            for k, v in sd.items():
                if k in msd:
                    msd[k].copy_(v.to(msd[k].dtype))
                    hit += 1
        print(f"[passk] {ckpt_name}@s{seed}: lora 装载 {hit}/{len(sd)} 参数",
              flush=True)
    return m.to(device)


@torch.no_grad()
def sample_problem(m, tok, prompt: str, k: int, max_new: int, device: str,
                   gen_batch: int, seed: int):
    """同题 k 条纯采样; 返回每条的 completion token 列表(截到首个 EOS 含)。"""
    import torch
    gen = torch.Generator(device="cpu")
    # HF 采样用全局 CUDA 种子; 每题独立种子保证可复现
    torch.manual_seed(seed)
    ids = tok(prompt)["input_ids"]
    outs = [None] * k
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    old_side = tok.padding_side
    tok.padding_side = "left"
    eos = tok.eos_token_id
    try:
        for b0 in range(0, k, gen_batch):
            nb = min(gen_batch, k - b0)
            inp = torch.tensor([ids] * nb, device=device)
            att = torch.ones_like(inp)
            g = m.generate(input_ids=inp, attention_mask=att,
                           max_new_tokens=max_new,
                           do_sample=True, temperature=1.0, top_p=1.0,
                           top_k=0, eos_token_id=eos, pad_token_id=eos)
            g = g[:, len(ids):].tolist()
            for j in range(nb):
                row = g[j]
                if eos in row:
                    row = row[:row.index(eos) + 1]
                outs[b0 + j] = row
    finally:
        tok.padding_side = old_side
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--ckpt-name", required=True,
                    help="base | v8 | d_cur | 任意含 seed*/F0/F0_lora.pt 的根目录名")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--max-new-default", type=int, default=220)
    ap.add_argument("--pools", default="ood_len,comp,cf,iid",
                    help="逗号分隔; 可用 t4comp/t4cf(§10.7 T4 路由池)")
    ap.add_argument("--max-new", type=int, default=0,
                    help=">0 覆盖全部池生成预算(§10.7 的 448 描述臂)")
    ap.add_argument("--limit", type=int, default=0,
                    help="每池只取前 N 题(0=全量; smoke 用)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from . import pilot as cpu_pilot
    from .o1_cot import _mk_prompt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[passk] ckpt={args.ckpt_name}@s{args.seed} device={device} "
          f"k={args.k} T=1.0 top_p=1.0 top_k=0", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_DIR)

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pools = {}
    for name in args.pools.split(","):
        sp, fam, mn = POOL_SPEC[name]
        if args.max_new > 0:
            mn = args.max_new
        pool = [r for r in recs if r["split_role"] == sp]
        if fam:
            pool = [r for r in pool if r["family"] == fam]
        if args.limit:
            pool = pool[:args.limit]
        pools[name] = (pool, mn)
        print(f"[passk] 池 {name}: n={len(pool)} max_new={mn}", flush=True)

    m = load_model(args.ckpt_name, args.lora_rank, device, args.seed)
    eos = tok.eos_token_id
    t00 = time.time()
    out = {"ckpt": args.ckpt_name, "seed": args.seed, "k": args.k,
           "temperature": 1.0, "top_p": 1.0, "top_k": 0,
           "protocol_note": "pass@k(T=1.0) 纯采样; 不可与贪心协议数字直接比较",
           "pools": {}}
    for name, (pool, mn) in pools.items():
        probs, t0 = [], time.time()
        for pi, r in enumerate(pool):
            prompt = _mk_prompt(r, "cot")
            gens = sample_problem(m, tok, prompt, args.k, mn, device,
                                  args.gen_batch,
                                  args.seed * 100003 + pi)
            c = ha = hm = 0
            for ids in gens:
                g = tok.decode([t for t in ids if t != eos])
                g = g.split("<|endoftext|>")[0]
                ans_txt = g.split("答案")[-1].lstrip("：: ")
                ok = cpu_pilot.verify_answer(
                    r, cpu_pilot.parse_answer(r["family"], ans_txt))
                c += int(bool(ok))
                ha += int("答案" in g)
                hm += int(eos not in ids and len(ids) >= mn)
            probs.append({"sample_id": r["sample_id"],
                          "template_id": r["template_id"],
                          "family": r["family"], "c": c, "n": args.k,
                          "has_ans": ha, "hit_max": hm})
            if (pi + 1) % 10 == 0 or pi + 1 == len(pool):
                print(f"[passk] {name} {pi+1}/{len(pool)} "
                      f"({time.time()-t0:.0f}s, 总 {time.time()-t00:.0f}s)",
                      flush=True)
        curve = {str(k): round(sum(pass_at_k(p["n"], p["c"], k)
                                   for p in probs) / len(probs), 4)
                 for k in KS if k <= args.k}
        mean_c = sum(p["c"] for p in probs) / len(probs)
        tot = {"n_problems": len(probs),
               "mean_correct_per_problem": round(mean_c, 3),
               "mean_has_ans_rate": round(sum(p["has_ans"] for p in probs)
                                          / (len(probs) * args.k), 4),
               "mean_hit_max_rate": round(sum(p["hit_max"] for p in probs)
                                          / (len(probs) * args.k), 4),
               "pass_at_k": curve, "problems": probs}
        # t4comp 子池(comp 内 T4)同一次采样分开报告(§10.1)
        if name == "comp":
            t4p = [p for p in probs if p["family"] == "T4"]
            tot["t4comp_pass_at_k"] = {
                str(k): round(sum(pass_at_k(p["n"], p["c"], k)
                                  for p in t4p) / max(len(t4p), 1), 4)
                for k in KS if k <= args.k}
            tot["t4comp_n_problems"] = len(t4p)
        out["pools"][name] = tot
        print(f"[passk] == {name} pass@k: {curve}", flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    print(f"[passk] 完成 -> {args.out} ({time.time()-t00:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
