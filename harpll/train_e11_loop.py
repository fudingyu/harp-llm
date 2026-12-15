# -*- coding: utf-8 -*-
"""实验 11 训练:循环/递归深度(权重内)。三个臂共用本脚本。

臂(预注册 §4):
  A  loop   : 6 ep,层 [8,20) 循环,训练轮数从 {2,3} 采样
  C  ctrl6  : 6 ep,不装循环(= 同代码路径的无循环对照)
  B  ctrl12 : 12 ep,不装循环(训练算力对齐臂,≈ A 的 1.75–2 倍)

除 --loop/--epochs 外全部超参一致(与 M50r 同配方):LoRA r16/α32、lr 1e-4、
warmup 20、clip 1.0、有效批 8、ctx 2048、episode_order(F0)、数据 mix_M50。
门单独一个 param group,lr 1e-3(零初始化标量族,量级小)。

用法(VPS,三件套):
  env -C /root/harpll_cot_env \
    PYTHONPATH=/root/harpll_cot_env/env/perf_triton:/root/harpll_cot_env/env/perf_deps:/root/harpll_cot_env \
    HARP_HF_DIR=/root/harpll_cot_env/model/Qwen3.5-0.8B-hf \
    python -m harpll.train_e11_loop --arm A --epochs 6 --loop \
      --out-root out_e11
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from .o1_gate2 import inject_lora, lora_alpha, lora_rank
from .loopdepth import install_loop, text_model
from .o1_cot import batch_pad, build_rows, episode_order
from .t1_value import load_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="A")
    ap.add_argument("--data", default="data/mix_M50")
    ap.add_argument("--out-root", default="out_e11")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gate-lr", type=float, default=1e-3)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--loop-lo", type=int, default=8)
    ap.add_argument("--loop-hi", type=int, default=20)
    ap.add_argument("--rounds", default="2,3",
                    help="训练轮数候选(逗号分隔);只在 --loop 时生效")
    ap.add_argument("--g-init", type=float, default=0.0,
                    help="循环门初值(E11=0;E11-v2=0.25)")
    ap.add_argument("--freeze-epochs", type=int, default=0,
                    help="前 N 个 epoch 只训循环层[lo,hi)的 LoRA 与门(E11-v2=1)")
    ap.add_argument("--view", default="",
                    help="强制视角(如 nl_grid2d);空=按 VIEWS 随机")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-steps", type=int, default=0,
                    help=">0 时到该步就停(冒烟用;正式跑必须为 0)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    rounds_pool = [int(x) for x in args.rounds.split(",") if x.strip()]
    rounds_rng = random.Random(args.seed * 31 + 7)

    from transformers import AutoModelForCausalLM
    from .o1_gate2 import HF_DIR
    dt = getattr(torch, args.dtype)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=dt)
    inject_lora(m, r=lora_rank(), alpha=lora_alpha())
    n_loop = 0
    if args.loop:
        ctl = install_loop(m, args.loop_lo, args.loop_hi,
                           rounds=rounds_pool[0], g_init=args.g_init)
        n_loop = args.loop_hi - args.loop_lo
        print(f"[E11] loop ON 层[{args.loop_lo},{args.loop_hi}) "
              f"轮数采样={rounds_pool} g_init={args.g_init}", flush=True)
    else:
        ctl = None
        print("[E11] loop OFF", flush=True)
    m.to(args.device).train()

    gate_params = [ctl.gate.g] if ctl is not None else []
    gate_ids = {id(p) for p in gate_params}
    lora_params = [p for p in m.parameters()
                   if p.requires_grad and id(p) not in gate_ids]
    lora_named = [(n, p) for n, p in m.named_parameters()
                  if p.requires_grad and id(p) not in gate_ids]

    def _layer_of(name):
        import re
        mm = re.search(r"\.layers\.(\d+)\.", name)
        return int(mm.group(1)) if mm else -1

    def _set_freeze(only_loop):
        for n, p in lora_named:
            p.requires_grad_(True if not only_loop
                             else args.loop_lo <= _layer_of(n) < args.loop_hi)
        if only_loop:
            print(f"[E11] ep1 冻结非循环层 LoRA(仅层[{args.loop_lo},"
                  f"{args.loop_hi}) + 门可训)", flush=True)

    groups = [{"params": lora_params, "lr": args.lr}]
    if gate_params:
        groups.append({"params": gate_params, "lr": args.gate_lr})
    opt = torch.optim.AdamW(groups)
    head = getattr(m, "lm_head", None) or m.model.embed_tokens
    if args.freeze_epochs > 0 and ctl is not None:
        _set_freeze(True)

    tok = load_tok()
    accum = max(1, 8 // args.micro)
    warmup, step, t0 = 20, 0, time.time()
    log = []
    out_dir = os.path.join(args.out_root, args.arm, f"seed{args.seed}", args.cond)
    os.makedirs(out_dir, exist_ok=True)

    for ep in range(args.epochs):
        done = False
        if ctl is not None and args.freeze_epochs > 0 and ep == args.freeze_epochs:
            _set_freeze(False)
            print(f"[E11] ep{ep+1} 解冻全部 LoRA", flush=True)
        rows = build_rows(args.data, tok, "train", fmt="cot", seed=1000 + ep,
                          ctx=args.ctx, view=(args.view or None))
        if args.view and args.view != "nl":
            bad = [x for x in rows
                   if x[3].get("family") == "T1" and x[2] != args.view]
            if bad:
                raise RuntimeError(
                    f"视角静默回退: {len(bad)} 条 T1 不是 {args.view}")
        order = episode_order(rows, rng)
        print(f"[E11:{args.arm}] ep{ep+1} rows={len(rows)} "
              f"maxlen={max(len(x[0]) for x in rows)}", flush=True)
        opt.zero_grad()
        ep_loss = []
        for bi, i0 in enumerate(range(0, len(order), args.micro)):
            chunk = order[i0:i0 + args.micro]
            ids, att, msk = batch_pad(chunk, tok)
            ids = ids.to(args.device)
            att = att.to(args.device)
            msk = msk.to(args.device)
            if ctl is not None:
                ctl.set_rounds(rounds_rng.choice(rounds_pool))
            h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            pos = msk.nonzero(as_tuple=True)
            sel = head(h[pos[0], pos[1]]).float()
            tgt = ids[:, 1:][pos]
            loss = torch.nn.functional.cross_entropy(
                sel, tgt, reduction="sum") / msk.sum().clamp(min=1)
            (loss / accum).backward()
            ep_loss.append(float(loss))
            if (bi + 1) % accum == 0 or i0 + args.micro >= len(order):
                torch.nn.utils.clip_grad_norm_(lora_params + gate_params, 1.0)
                for gi, gp in enumerate(opt.param_groups):
                    gp["lr"] = (args.lr if gi == 0 else args.gate_lr) * \
                        min(1.0, (step + 1) / warmup)
                opt.step()
                opt.zero_grad()
                step += 1
                if not math.isfinite(float(loss)):
                    raise RuntimeError(f"NaN@{args.arm}@step{step}")
                if step % 20 == 0:
                    gs = ctl.gate_stats() if ctl is not None else None
                    print(f"[E11:{args.arm}] ep{ep+1} step{step} "
                          f"loss={float(loss):.4f} "
                          f"gate={gs['abs_mean'] if gs else 0:.4f} "
                          f"({time.time()-t0:.0f}s)", flush=True)
                if args.max_steps and step >= args.max_steps:
                    done = True
                    break
        torch.cuda.empty_cache()
        gs = ctl.gate_stats() if ctl is not None else None
        log.append({"ep": ep + 1, "step": step,
                    "loss_mean": round(float(np.mean(ep_loss)), 4),
                    "gate": gs, "sec": round(time.time() - t0)})
        print(f"[E11:{args.arm}] ep{ep+1}/{args.epochs} 完成 "
              f"loss={np.mean(ep_loss) if ep_loss else float('nan'):.4f} "
              f"gate={gs} ({time.time()-t0:.0f}s)", flush=True)
        if done:
            break
        sd = {n: p.detach().cpu() for n, p in m.named_parameters()
              if n.endswith((".A", ".B")) or "loop_gate" in n or p.requires_grad}
        torch.save(sd, os.path.join(out_dir, f"{args.cond}_ep{ep+1}.pt"))

    sd = {n: p.detach().cpu() for n, p in m.named_parameters()
          if n.endswith((".A", ".B")) or "loop_gate" in n or p.requires_grad}
    torch.save(sd, os.path.join(out_dir, f"{args.cond}_lora.pt"))
    with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "steps": step, "loop_layers": n_loop,
                   "log": log}, f, ensure_ascii=False, indent=1)
    print(f"[E11:{args.arm}] saved {out_dir}/{args.cond}_lora.pt "
          f"({step} steps)", flush=True)


if __name__ == "__main__":
    main()
