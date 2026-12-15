# -*- coding: utf-8 -*-
"""0a SE-BoN：3 seed 各 22/22/20 采样并按题取并集（PREREG §10.8）。

用法(VPS):
  python -m harpll.sebn --max-new 220 --out out_t4bo/bestof_mn220.json
"""
import argparse
import json
import os

import torch

from .o1_gate2 import inject_lora, HF_DIR
from .o1_cot import _mk_prompt
from . import pilot as cpu_pilot
from .passk import sample_problem

POOLS = {"t4comp": ("ood_comp", "T4"), "t4cf": ("counterfactual", "T4")}


def load_seed(root, seed, rank, device):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.eval()
    inject_lora(m, r=rank)
    ck = os.path.join(root, f"seed{seed}", "F0", "F0_lora.pt")
    sd = torch.load(ck, map_location="cpu")
    msd = dict(m.named_parameters())
    hit = 0
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
                hit += 1
    print(f"[sebn] seed{seed} 装载 {hit}/{len(sd)} <- {ck}", flush=True)
    return m.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--root", default="out_v8")
    ap.add_argument("--seeds", default="20261113,20261114,20261115")
    ap.add_argument("--alloc", default="22,22,20")
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0,
                    help="每池只取前 N 题(0=全量; smoke 用)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [int(s) for s in args.seeds.split(",")]
    alloc = [int(x) for x in args.alloc.split(",")]
    assert len(seeds) == len(alloc)
    print(f"[sebn] device={device} seeds={seeds} alloc={alloc} "
          f"max_new={args.max_new}", flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pools = {}
    for name, (sp, fam) in POOLS.items():
        pools[name] = [r for r in recs
                       if r["split_role"] == sp and r["family"] == fam]
        if args.limit:
            pools[name] = pools[name][:args.limit]
        print(f"[sebn] 池 {name}: {len(pools[name])} 题", flush=True)

    counts = {name: {r["sample_id"]: [0] * len(seeds) for r in pool}
              for name, pool in pools.items()}
    eos = tok.eos_token_id
    for si, seed in enumerate(seeds):
        m = load_seed(args.root, seed, args.lora_rank, device)
        for name, pool in pools.items():
            for pi, r in enumerate(pool):
                gens = sample_problem(
                    m, tok, _mk_prompt(r, "cot"), alloc[si], args.max_new,
                    device, args.gen_batch, seed * 100003 + pi)
                c = 0
                for ids in gens:
                    g = tok.decode([t for t in ids if t != eos])
                    g = g.split("<|endoftext|>")[0]
                    ans = g.split("答案")[-1].lstrip("：: ")
                    ok = cpu_pilot.verify_answer(
                        r, cpu_pilot.parse_answer(r["family"], ans))
                    c += int(bool(ok))
                counts[name][r["sample_id"]][si] = c
            print(f"[sebn] seed{seed} {name} 完成", flush=True)
        del m
        torch.cuda.empty_cache()

    out = {"seeds": seeds, "alloc": alloc, "max_new": args.max_new,
           "protocol_note": "union over seeds; T=1.0 pure sampling",
           "pools": {}}
    for name, pool in pools.items():
        per = []
        for r in pool:
            cc = counts[name][r["sample_id"]]
            per.append({"sample_id": r["sample_id"], "counts": cc,
                        "union_ok": any(x > 0 for x in cc)})
        solved = sum(1 for x in per if x["union_ok"])
        per_seed = [sum(1 for x in per if x["counts"][i] > 0)
                    for i in range(len(seeds))]
        out["pools"][name] = {"n_problems": len(pool),
                              "solved_union": solved,
                              "per_seed_solved": per_seed,
                              "problems": per}
        print(f"[sebn] == {name}: union {solved}/{len(pool)}  "
              f"per_seed={per_seed}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[sebn] 完成 -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
