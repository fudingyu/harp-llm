# -*- coding: utf-8 -*-
"""TheRock HIP 崩溃根因探针(2026-11-17)。

背景:D1 GPU 训练两轮均崩在第 120 个优化器步的 backward(hipErrorLaunchFailure),
样本/epoch/微批位置均不同 → 步数/累计资源型故障,非毒样本。
主嫌:transformers SDPA 走 aotriton Flash/Efficient 后端(日志警告 experimental),
TheRock #7315 报告 Windows aotriton 镜像装载回归 → 0 module loads → null kernel
launch → sticky error 在后续 op 才爆。

本探针:同一 LoRA-SFT 步循环跑 N_MICRO 个微批,比较两种 SDPA 后端:
  mode=flash  默认(FLASH/EFFICIENT 优先)
  mode=math   强制 MATH(纯 PyTorch 实现,不碰 aotriton)
判据:MATH 200+ 微批不崩且吞吐可用 → 崩溃源锁定 aotriton → D1/E2 可用
      sdp_kernel(MATH) 续训;两模式都崩 → 更底层故障(驱动/编译器),GPU 线封存。
用法: .venv-rocm/Scripts/python.exe -m harpll.rocm_stability_probe --mode math
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from .o1_gate2 import inject_lora, HF_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["flash", "math"], default="math")
    ap.add_argument("--micro", type=int, default=210,
                    help="微批数(=120 优化器步×2 accum+余量)")
    args = ap.parse_args()

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from .o1_cot import build_rows, batch_pad
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    dev = "cuda"
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.train()
    inject_lora(m)
    m = m.to(dev)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    head_w = getattr(m, "lm_head", None) or m.model.embed_tokens

    rows = build_rows("out/pilot_v2", tok, "train", fmt="cot", seed=1004)
    rng = np.random.default_rng(20261117)
    order = rng.permutation(len(rows))
    bs, accum = 2, 4
    times = []
    t_all = time.time()
    if args.mode == "math":
        from torch.nn.attention import sdpa_kernel, SDPBackend
        cm = sdpa_kernel(SDPBackend.MATH)
    else:
        import contextlib
        cm = contextlib.nullcontext()
    with cm:
        for i0 in range(0, min(len(order), args.micro * bs), bs):
            chunk = [rows[j] for j in order[i0:i0 + bs]]
            ids, att, msk = batch_pad(chunk, tok)
            ids, att, msk = ids.to(dev), att.to(dev), msk.to(dev)
            t0 = time.time()
            h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            logits = head_w(h[:, :-1])
            pos = msk.nonzero(as_tuple=True)
            sel = logits[pos[0], pos[1]].float()
            tgt = ids[:, 1:][pos]
            loss = torch.nn.functional.cross_entropy(
                sel, tgt, reduction="sum") / msk.sum().clamp(min=1)
            (loss / accum).backward()
            if (i0 // bs) % accum == accum - 1:
                opt.step()
                opt.zero_grad()
            torch.cuda.synchronize()
            times.append(time.time() - t0)
            if not math.isfinite(float(loss)):
                print(f"[{args.mode}] NaN @ micro {i0//bs}", flush=True)
                break
            if (i0 // bs) % 40 == 0:
                print(f"[{args.mode}] micro {i0//bs} loss={float(loss):.4f} "
                      f"({time.time()-t_all:.0f}s)", flush=True)
    res = {"mode": args.mode, "micro_done": len(times),
           "s_per_micro": round(float(np.mean(times[-50:])), 2),
           "total_s": round(time.time() - t_all, 1),
           "verdict": "SURVIVED" if len(times) >= args.micro else "CRASHED"}
    with open(f"out/rocm_stability_{args.mode}.json", "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
