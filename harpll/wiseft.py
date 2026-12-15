# -*- coding: utf-8 -*-
"""WiSE-FT 权重插值 ckpt 构造（PREREG §10.8 0b）。

interp: θ(α) = (1-α)·θ_ep_late + α·θ_ep_early
  LoRA A/B 分别线性 → 两个 rank-16 更新之和 = rank-32 拼接:
    A' = [A_late; A_early]            (2r, in)
    B' = 2.0·[(1-α)B_late, αB_early]  (out, 2r)   # 烘焙 scale=2.0
  装载端 inject_lora(r=2r, alpha=32) → scale=1.0，等效原 scale(32/16=2.0)。
scale: θ(s) = base + s·Δθ_ep12 → B' = s·B_late（rank 16，装载端 scale=2.0 不变）。

用法:
  python -m harpll.wiseft --kind interp --seed 20261115 --early-ep 2 --alpha 0.5 \
      --out out_wiseft/e2a50
  python -m harpll.wiseft --kind scale --seed 20261115 --scale 0.5 --out out_wiseft/s50
"""
import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="out_v8")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--late-ep", type=int, default=12)
    ap.add_argument("--kind", choices=["interp", "scale"], required=True)
    ap.add_argument("--early-ep", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = os.path.join(args.src, f"seed{args.seed}", "F0")
    late = torch.load(os.path.join(d, f"F0_lora_ep{args.late_ep}.pt"),
                      map_location="cpu")
    a_keys = [k for k in late if k.endswith(".A")]
    r_late = late[a_keys[0]].shape[0]

    if args.kind == "interp":
        early = torch.load(os.path.join(d, f"F0_lora_ep{args.early_ep}.pt"),
                           map_location="cpu")
        new = {}
        for k, v in late.items():
            if k.endswith(".A"):
                new[k] = torch.cat([v, early[k]], dim=0)
            elif k.endswith(".B"):
                # 装载端 o1_gate2.lora_alpha() 默认 2*r (scale=2.0), 不可再乘 2.0 造成双倍放大
                new[k] = torch.cat(
                    [(1.0 - args.alpha) * v, args.alpha * early[k]], dim=1)
            else:
                new[k] = v
        new_rank = r_late * 2
    else:
        new = {k: (args.scale * v if k.endswith(".B") else v)
               for k, v in late.items()}
        new_rank = r_late

    dst = os.path.join(args.out, f"seed{args.seed}", "F0", "F0_lora.pt")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    torch.save(new, dst)
    print(f"[wiseft] {args.kind} seed{args.seed} "
          f"early={args.early_ep} alpha={args.alpha} scale={args.scale} "
          f"rank={new_rank} -> {dst}", flush=True)


if __name__ == "__main__":
    main()
