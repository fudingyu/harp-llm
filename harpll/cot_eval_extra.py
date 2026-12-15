# -*- coding: utf-8 -*-
"""冻结 split 里 v4/v5 从未评测的轴(ood_len/ood_style/ood_domain)补测。
用途:给"数据缩放是否买到长度/风格泛化"提供 F0@2502 vs F0@8762 的同口径读数。
协议:与 gen_eval 完全一致(fmt=cot, greedy, max_new=220, bs=8 已门禁)。

用法(VPS):
  python -m harpll.cot_eval_extra --root out_v5 --cond F0 --data data/pilot_v5 \
      --seeds 20261113,20261114,20261115 --splits ood_len,ood_style,ood_domain \
      --gen-batch 8 --device cuda
"""
from __future__ import annotations

import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--data", default="data/pilot_v5")
    ap.add_argument("--seeds", default="20261113,20261114,20261115")
    ap.add_argument("--splits", default="ood_len,ood_style,ood_domain")
    ap.add_argument("--families", default="",
                    help="只评指定族(逗号分隔,如 T1);空=全部")
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=16,
                    help="D 系 r64 臂的 ckpt 须配 64,默认 16=历史臂")
    ap.add_argument("--out", default=None)
    ap.add_argument("--diag", action="store_true",
                    help="逐样本诊断落盘 diag.jsonl(预算截断/答案行/长度)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .o1_gate2 import inject_lora, HF_DIR
    from .o1_cot import gen_texts, cpu_pilot

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    eos = tok.eos_token_id
    recs_all = [json.loads(l) for l in
                open(os.path.join(args.data, "samples.jsonl"),
                     encoding="utf-8")]
    fams = set(args.families.split(",")) if args.families else None
    pools = {}
    for sp in args.splits.split(","):
        pool = [r for r in recs_all if r["split_role"] == sp]
        if fams:
            pool = [r for r in pool if r["family"] in fams]
        pools[sp] = pool
        print(f"[extra] {sp}: n={len(pools[sp])}", flush=True)

    out_path = args.out or os.path.join(
        args.root.rstrip("/\\") + "_extra", "extra_evals.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    grand = {}
    if os.path.exists(out_path):
        grand = json.load(open(out_path, encoding="utf-8"))
    diag_path = os.path.join(os.path.dirname(out_path),
                             f"diag_mn{args.max_new}.jsonl")

    for seed_s in args.seeds.split(","):
        seed = int(seed_s)
        ckpt = os.path.join(args.root, f"seed{seed}", args.cond,
                            f"{args.cond}_lora.pt")
        m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
        m.eval()
        inject_lora(m, r=args.lora_rank)
        sd = torch.load(ckpt, map_location="cpu")
        msd = dict(m.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                if k in msd:
                    msd[k].copy_(v.to(msd[k].dtype))
        m = m.to(device)
        seed_res = grand.setdefault(str(seed), {})
        for sp, pool in pools.items():
            if not pool:
                continue
            ids_all = gen_texts(m, tok, pool, args.max_new, device, fmt="cot",
                                greedy_batch=args.gen_batch)
            ok_n, fam = 0, {}
            diag_rows = []
            for r, ids in zip(pool, ids_all):
                gen = tok.decode([t for t in ids if t != eos])
                gen = gen.split("<|endoftext|>")[0]
                ans_txt = gen.split("答案")[-1].lstrip("：: ")
                ok = cpu_pilot.verify_answer(
                    r, cpu_pilot.parse_answer(r["family"], ans_txt))
                f = fam.setdefault(r["family"], [0, 0])
                f[0] += int(bool(ok)); f[1] += 1
                ok_n += int(bool(ok))
                if args.diag:
                    a = r["answer"]
                    if r["family"] == "T1":
                        gold_len = len(a.get("actions") or [])
                    elif r["family"] == "T2":
                        gold_len = len(a.get("ops") or [])
                    else:
                        from . import t4_program
                        _, tr, _, _ = t4_program.interpret(r["params"]["prog"])
                        gold_len = len(tr)
                    diag_rows.append({
                        "seed": seed, "split": sp,
                        "sample_id": r["sample_id"],
                        "template_id": r["template_id"],
                        "family": r["family"], "gold_len": gold_len,
                        "n_new": len(ids),
                        "hit_max": bool(eos not in ids
                                        and len(ids) >= args.max_new),
                        "has_ans": "答案" in gen,
                        "ok": bool(ok),
                        "prompt_tok": len(tok(
                            r["views"]["nl"] + "\n步骤：\n")["input_ids"]),
                    })
            if args.diag:
                with open(diag_path, "a", encoding="utf-8") as f:
                    for x in diag_rows:
                        f.write(json.dumps(x, ensure_ascii=False) + "\n")
            seed_res[sp] = {"n": len(pool), "ok": ok_n,
                            "success": round(ok_n / max(len(pool), 1), 4),
                            "per_family": {k: f"{a}/{b}" for k, (a, b)
                                           in sorted(fam.items())}}
            print(f"[extra] seed{seed} {sp}: {ok_n}/{len(pool)} "
                  f"= {seed_res[sp]['success']}  {seed_res[sp]['per_family']}",
                  flush=True)
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
        json.dump(grand, open(out_path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    print(f"[extra] 完成 → {out_path}", flush=True)


if __name__ == "__main__":
    main()
