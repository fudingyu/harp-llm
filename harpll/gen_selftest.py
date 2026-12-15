# -*- coding: utf-8 -*-
"""批生成等价性门禁(v5 变更记录口径)。

对同一 checkpoint 跑 bs=1(逐条 greedy)与 bs=B(左 PAD 批量 greedy),
比较**新生成 token 序列逐 token 一致**。任何不一致都说明批量路径改变了
评测口径(bf16 批形状差异 / padding 泄漏 / 左 PAD 切片错位),必须先查清
再用于正式数字。

用法(VPS,GPU 空闲时):
  env -C /root/harpll_cot_env PYTHONPATH=/root/harpll_cot_env \
      HARP_HF_DIR=... python -m harpll.gen_selftest \
      --ckpt out_v5/seed20261113/F0/F0_lora_ep12.pt --split all --batch 8

`--n 0`(默认) = 整 split 全跑(ood_comp 48 条 → 结论最强,约 7 min)。
"""
import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .o1_gate2 import HF_DIR, inject_lora
from .o1_cot import COND_FMT, eval_splits, gen_texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v5")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cond", default="F0", help="决定 fmt(prompt 形态)")
    ap.add_argument("--split", default="ood_comp", help="split 名或 all")
    ap.add_argument("--n", type=int, default=0, help="每 split 抽样条数(0=全跑)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=0, help="0=按 cond 默认")
    args = ap.parse_args()

    fmt = COND_FMT[args.cond]
    max_new = args.max_new or {"direct": 40, "cot": 220, "plan": 280}[fmt]
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    all_splits = eval_splits(args.data)
    names = list(all_splits) if args.split == "all" else [args.split]

    print(f"[selftest] cond={args.cond} fmt={fmt} batch={args.batch} "
          f"max_new={max_new} splits={names} n={args.n or 'all'}", flush=True)

    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.eval()
    inject_lora(m)
    sd = torch.load(args.ckpt, map_location="cpu")
    msd = dict(m.named_parameters())
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
    m = m.to("cuda")

    total_bad = total = 0
    for sp in names:
        recs = sorted(all_splits[sp], key=lambda r: r["family"])
        if args.n:
            step = max(1, len(recs) // args.n)
            recs = recs[::step][:args.n]
        t0 = time.time()
        a = gen_texts(m, tok, recs, max_new, "cuda", fmt=fmt, greedy_batch=1)
        t1 = time.time()
        b = gen_texts(m, tok, recs, max_new, "cuda", fmt=fmt,
                      greedy_batch=args.batch)
        t2 = time.time()
        bad = 0
        pad_only = 0
        eos = tok.eos_token_id
        for i, (x, y) in enumerate(zip(a, b)):
            # 判分消费的口径:gen_eval 先剔掉全部 eos 再 decode
            cx = [t for t in x if t != eos]
            cy = [t for t in y if t != eos]
            if cx == cy:
                if x != y:  # 仅尾部 pad 差异(批量填充),不影响判分
                    pad_only += 1
                continue
            bad += 1
            div = next((j for j in range(min(len(cx), len(cy))) if cx[j] != cy[j]),
                       min(len(cx), len(cy)))
            print(f"  DIFF {sp}[{i}] {recs[i]['family']} "
                  f"len {len(cx)}→{len(cy)} 首个分歧@{div}", flush=True)
            print(f"    bs1 : {tok.decode(cx[max(0, div - 6):div + 10])!r}",
                  flush=True)
            print(f"    bsN : {tok.decode(cy[max(0, div - 6):div + 10])!r}",
                  flush=True)
        total_bad += bad
        total += len(recs)
        print(f"[{sp}] 判分口径全等 {len(recs) - bad}/{len(recs)}  "
              f"(其中仅尾部 pad 差异 {pad_only} 条)  "
              f"bs1={t1-t0:.1f}s bs{args.batch}={t2-t1:.1f}s "
              f"加速 {(t1-t0)/max(t2-t1, 1e-9):.2f}×", flush=True)

    print(f"[selftest] 合计 全等 {total - total_bad}/{total}", flush=True)
    if total_bad:
        print("[selftest] FAIL: 批量路径改变生成结果,不得用于正式数字",
              flush=True)
        raise SystemExit(1)
    print("[selftest] PASS", flush=True)


if __name__ == "__main__":
    main()
