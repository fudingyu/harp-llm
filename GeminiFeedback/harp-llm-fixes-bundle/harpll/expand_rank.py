# -*- coding: utf-8 -*-
"""把 r16 LoRA 适配器扩展成 r_out(默认 32),用于容量实验 D。

原理:LoraLine 输出 = scale · (x Aᵀ Bᵀ),scale = alpha/r。
把新秩按行块拼接:
    A_out = [A_src ; A_new]        (r_out × in)
    B_out = [B_src , 0]            (out × r_out)
多出的 16 行 B 全零 ⇒ 新增秩贡献恒为 0 ⇒ **初始函数与源 ckpt 逐位等价**。
再令 alpha_out = 2·r_out,保持 scale 不变(=2),因此扩展后第一个 forward
应与源模型输出完全一致(可用 eval 复现 0.78/0.66/0.32 校验)。

用法(VPS):
  python -m harpll.expand_rank \
      --src out_k/best/seed20261113/a06/a06_lora.pt \
      --dst-root out_d/init32 --cond F0 --seed 20261113 --r-out 32
"""
from __future__ import annotations

import argparse
import os

import torch


def expand(sd, r_out, r_src, gen):
    out = {}
    n_pairs = 0
    for k, v in sd.items():
        if k.endswith(".A") and v.dim() == 2 and v.shape[0] == r_src:
            base = k[:-2]
            kb = base + ".B"
            if kb not in sd:
                out[k] = v
                continue
            b = sd[kb]
            assert b.shape[1] == r_src, (k, b.shape)
            extra = r_out - r_src
            a_new = (torch.randn(extra, v.shape[1], generator=gen) * 0.01).to(v.dtype)
            b_new = torch.zeros(b.shape[0], extra, dtype=b.dtype)
            out[k] = torch.cat([v, a_new], 0).contiguous()
            out[kb] = torch.cat([b, b_new], 1).contiguous()
            n_pairs += 1
        elif k in out:
            continue  # 已由 .A 分支成对写出
        elif k.endswith(".B"):
            if (k[:-2] + ".A") not in sd:
                raise KeyError(f"孤立的 LoRA B 权重(缺少配对 .A): {k}")
        else:
            out[k] = v
    return out, n_pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst-root", required=True)
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--r-out", type=int, default=32)
    ap.add_argument("--r-src", type=int, default=0, help="0=自动探测")
    ap.add_argument("--check", default="", help="可选:再载入一个 r_out ckpt 比对")
    args = ap.parse_args()

    sd = torch.load(args.src, map_location="cpu")
    if args.r_src <= 0:
        rs = {v.shape[0] for k, v in sd.items() if k.endswith(".A")
              and v.dim() == 2}
        assert len(rs) == 1, f"rank 不一致: {rs}"
        args.r_src = rs.pop()
    print(f"[expand] src rank={args.r_src} -> {args.r_out}, "
          f"keys={len(sd)}", flush=True)

    gen = torch.Generator().manual_seed(args.seed)
    out, n = expand(sd, args.r_out, args.r_src, gen)
    print(f"[expand] expanded pairs={n}", flush=True)

    dst_dir = os.path.join(args.dst_root, f"seed{args.seed}", args.cond)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, f"{args.cond}_lora.pt")
    torch.save(out, dst)
    print(f"[expand] saved {dst}", flush=True)

    # 自检:拼接后新秩贡献应为 0
    worst = 0.0
    for k, v in out.items():
        if k.endswith(".B"):
            base = k[:-2]
            r_src = args.r_src
            if out[base + ".A"].shape[0] == args.r_out:
                worst = max(worst, float(v[:, r_src:].abs().max()))
    print(f"[expand] max |B_extra| = {worst:.3e} (应为 0)", flush=True)
    assert worst == 0.0, "新秩 B 块非零,扩展将改变函数"

    if args.check:
        chk = torch.load(args.check, map_location="cpu")
        bad = 0
        for k, v in chk.items():
            if k not in out or out[k].shape != v.shape:
                bad += 1
        print(f"[expand] check vs {args.check}: shape mismatch keys={bad}",
              flush=True)


if __name__ == "__main__":
    main()
