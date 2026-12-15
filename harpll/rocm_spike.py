# -*- coding: utf-8 -*-
"""ROCm spike:gfx1103 HIP 上跑真实 LoRA-SFT 步(答案区 CE),测吞吐+显存。

通过判据(预注册 O1-TRAINING-ENV-v1 §5-A):loss 有限、backward 无缺核错误、
实测 s/step < CPU 19s/step 的 1/3(即 ≥3×)。结果写 out/rocm_spike.json。
用法: .venv-rocm/Scripts/python.exe -m harpll.rocm_spike
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch

from .o1_gate2 import inject_lora, build_rows, batch_rows, HF_DIR, ANS_MARK


def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    res = {"torch": torch.__version__, "device": None}
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    print("[load] bf16 → HIP ...", flush=True)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.train()
    n_lora = inject_lora(m)  # 先注入(新参数默认 CPU),再整体上 HIP
    m = m.to(dev)
    params = [p for p in m.parameters() if p.requires_grad]
    n_par = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=1e-4)
    res["device"] = torch.cuda.get_device_name(0)
    res["n_lora"], res["n_trainable_M"] = n_lora, round(n_par / 1e6, 2)
    free, total = torch.cuda.mem_get_info()
    res["gpu_mem_GiB"] = round((total - free) / 2**30, 2)
    print(f"[lora] {n_lora} 模块 {n_par/1e6:.2f}M | GPU 已用 "
          f"{(total-free)/2**30:.2f} GiB", flush=True)

    rows = build_rows("out/pilot_v2", tok, "train", views=None, seed=1000)
    rng = np.random.default_rng(20261117)
    order = rng.permutation(len(rows))
    bs = 4            # micro-batch(248k 词表 logits 显存所限)
    accum = 2         # 梯度累积 ×2 → 等效 bs8(冻结配方),数学等价
    steps = 14
    warmup = 4
    times, losses, gns = [], [], []
    step = 0
    t_all = time.time()
    for i0 in range(0, min(len(order), steps * bs), bs):
        chunk = [rows[j] for j in order[i0:i0 + bs]]
        ids, att, msk = batch_rows(chunk, tok, bs)
        ids, att, msk = ids.to(dev), att.to(dev), msk.to(dev)
        t0 = time.time()
        out = m(input_ids=ids, attention_mask=att)
        lg = out.logits[:, :-1, :]
        # 答案区位置抽稀后算 CE(248k 词表全位 fp32 CE ≈3.3GB,OOM 根源)
        pos = msk.nonzero(as_tuple=True)
        sel = lg[pos[0], pos[1]].float()          # [N, V] 仅答案位
        tgt = ids[:, 1:][pos]                     # [N]
        loss = torch.nn.functional.cross_entropy(
            sel, tgt, reduction="sum") / msk.sum().clamp(min=1)
        (loss / accum).backward()
        if (i0 // bs) % accum == accum - 1 or i0 + bs >= len(order):
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            gns.append(float(gn))
        torch.cuda.synchronize()
        dt = time.time() - t0
        step += 1
        losses.append(float(loss))
        if step > warmup:
            times.append(dt)
        print(f"[step{step}] {dt:.2f}s loss={float(loss):.4f} "
              f"mem={torch.cuda.memory_allocated()/2**30:.2f}GiB",
              flush=True)
    res["train_sec_total"] = round(time.time() - t_all, 1)
    res["s_per_micro_step"] = round(float(np.mean(times)), 2)
    res["s_per_full_step_bs8"] = round(res["s_per_micro_step"] * accum, 2)
    res["speedup_vs_cpu"] = round(19.0 / res["s_per_full_step_bs8"], 1)
    res["loss_first_last"] = [round(losses[0], 4), round(losses[-1], 4)]
    res["nan"] = not all(math.isfinite(x) for x in losses)
    free, total = torch.cuda.mem_get_info()
    res["gpu_mem_after_GiB"] = round((total - free) / 2**30, 2)
    res["verdict"] = ("GO" if (res["s_per_full_step_bs8"] < 19 / 3 and not res["nan"])
                      else "NO-GO")
    with open("out/rocm_spike.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
