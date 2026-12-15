# -*- coding: utf-8 -*-
"""E1: GRPO 放大(PLEREG v5 §10.3, 2026-11-23 冻结)——自实现循环,零新依赖。

设计(§10.3 冻结值): v8 F0 ckpt 续起, LoRA r16/alpha32 不变; train 全混合池
3168 行(T1+T2+T4, 不单族); 每步 P=8 prompts × G=8 completions, T=1.0
top_p=1.0 top_k=0, max_new 320; 奖励 r = 1.0*verify 正确 + 0.1*含答案行;
组内优势 (r-mean)/std, std=0 组整组丢弃(DAPO 零方差过滤); token-level PG
- sum(A*logp)/sum_tokens, mu=1(比值恒 1, clip 惰性——预注册注明), 无 KL(DAPO);
AdamW 仅 LoRA, lr 2e-5, warmup 10, clip 1.0; 400 步/seed, 每 100 步存档,
终档同时写 F0_lora.pt(评测工具路径兼容)。

用法(VPS):
  python -m harpll.grpo_e1 --seed 20261113 --steps 400 --out out_e1
  python -m harpll.grpo_e1 --seed 20261113 --steps 400 --out out_e1 --resume
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import time

import numpy as np
import torch

from .o1_gate2 import inject_lora, HF_DIR, ANS_MARK
from .o1_cot import STEPS_MARK
from . import pilot as cpu_pilot

R, ALPHA = 16, 32.0


def load_init(init_ckpt: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.train()
    inject_lora(m, r=R, alpha=ALPHA)
    if init_ckpt:
        sd = torch.load(init_ckpt, map_location="cpu")
        msd = dict(m.named_parameters())
        hit = 0
        with torch.no_grad():
            for k, v in sd.items():
                if k in msd:
                    msd[k].copy_(v.to(msd[k].dtype))
                    hit += 1
        print(f"[e1] init ckpt 装载 {hit}/{len(sd)}: {init_ckpt}", flush=True)
    return m.to(device), tok


@torch.no_grad()
def rollout(m, tok, prompts, g, max_new, device, gen_batch):
    """每 prompt g 条采样; 返回 (completion_ids 列表, 与 prompts 对齐的分组)。"""
    eos = tok.eos_token_id
    flat = [p for p in prompts for _ in range(g)]
    outs = [None] * len(flat)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    old_side = tok.padding_side
    tok.padding_side = "left"
    try:
        lens = [len(tok(p)["input_ids"]) for p in flat]
        order = sorted(range(len(flat)), key=lambda i: -lens[i])
        for b0 in range(0, len(order), gen_batch):
            idx = order[b0:b0 + gen_batch]
            enc = tok([flat[i] for i in idx], padding=True, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            att = enc["attention_mask"].to(device)
            width = ids.shape[1]
            gg = m.generate(input_ids=ids, attention_mask=att,
                            max_new_tokens=max_new, do_sample=True,
                            temperature=1.0, top_p=1.0, top_k=0,
                            eos_token_id=eos, pad_token_id=eos)
            gg = gg[:, width:].tolist()
            for j, i in enumerate(idx):
                row = gg[j]
                if eos in row:
                    row = row[:row.index(eos) + 1]
                outs[i] = row
    finally:
        tok.padding_side = old_side
    return [outs[i * g:(i + 1) * g] for i in range(len(prompts))]


def reward_of(tok, rec, ids, eos):
    g = tok.decode([t for t in ids if t != eos])
    g = g.split("<|endoftext|>")[0]
    ans_txt = g.split("答案")[-1].lstrip("：: ")
    ok = cpu_pilot.verify_answer(
        rec, cpu_pilot.parse_answer(rec["family"], ans_txt))
    return 1.0 * float(bool(ok)) + 0.1 * float("答案" in g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--out", default="out_e1")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--prompts", type=int, default=8, help="P: 每步 prompt 数")
    ap.add_argument("--group", type=int, default=8, help="G: 每 prompt 采样数")
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--init-ckpt", default=None,
                    help="默认 out_v8/seed{seed}/F0/F0_lora.pt")
    ap.add_argument("--resume", action="store_true",
                    help="从 out 目录最新 grpo_stepN.pt 续跑")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = args.seed
    out_dir = os.path.join(args.out, f"seed{seed}", "F0")
    os.makedirs(out_dir, exist_ok=True)
    init = args.init_ckpt or os.path.join("out_v8", f"seed{seed}", "F0",
                                          "F0_lora.pt")
    m, tok = load_init(init, device)
    eos = tok.eos_token_id
    head_w = getattr(m, "lm_head", None) or m.model.embed_tokens

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == "train"]
    print(f"[e1] seed{seed} train 池 {len(pool)} 行 device={device}", flush=True)
    params = [p for p in m.parameters() if p.requires_grad]
    n_par = sum(p.numel() for p in params)
    print(f"[e1] 可训参数 {n_par/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr)

    rng = np.random.default_rng(seed)
    start = 0
    if args.resume:
        cks = glob.glob(os.path.join(out_dir, "grpo_step*.pt"))
        if cks:
            latest = max(cks, key=lambda p: int(
                re.search(r"step(\d+)\.pt$", p).group(1)))
            start = int(re.search(r"step(\d+)\.pt$", latest).group(1))
            sd = torch.load(latest, map_location="cpu")
            msd = dict(m.named_parameters())
            with torch.no_grad():
                for k, v in sd.items():
                    if k in msd:
                        msd[k].copy_(v)
            print(f"[e1] resume step{start} from {latest}", flush=True)
            opt = torch.optim.AdamW(params, lr=args.lr)

    log_path = os.path.join(out_dir, "train_log.json")
    log = []
    if args.resume and os.path.exists(log_path):
        log = [e for e in json.load(open(log_path, encoding="utf-8"))
               if e["step"] <= start]

    # episode 式 prompt 轮换: 洗牌分块, 用尽重洗
    order = rng.permutation(len(pool))
    ptr = 0
    t0 = time.time()
    for step in range(start + 1, args.steps + 1):
        torch.manual_seed(seed * 7919 + step)
        if ptr + args.prompts > len(pool):
            order = rng.permutation(len(pool))
            ptr = 0
        idxs = order[ptr:ptr + args.prompts]
        ptr += args.prompts
        recs_b = [pool[int(i)] for i in idxs]
        prompts = [r["views"]["nl"] + STEPS_MARK for r in recs_b]
        groups = rollout(m, tok, prompts, args.group, args.max_new,
                         device, args.gen_batch)
        # 奖励(每序列只算一次) + 组优势(std=0 组丢弃)
        all_rs = [[reward_of(tok, rec, ids, eos) for ids in gens]
                  for rec, gens in zip(recs_b, groups)]
        reward_mean = float(np.mean([np.mean(rs) for rs in all_rs]))
        corr = sum(int(r >= 1.0) for rs in all_rs for r in rs)
        seqs = []
        keep_frac = 0
        for rec, gens, rs in zip(recs_b, groups, all_rs):
            mu, sd_ = float(np.mean(rs)), float(np.std(rs))
            if sd_ < 1e-6:
                continue
            keep_frac += 1
            for r_, ids in zip(rs, gens):
                a = (r_ - mu) / (sd_ + 1e-8)
                if abs(a) < 1e-8:
                    continue  # 组内均值个体: A=0 无梯度
                seqs.append((rec, ids, a))
        if not seqs:
            log.append({"step": step, "reward_mean": round(reward_mean, 4),
                        "corr_rate": round(corr / (len(recs_b) * args.group), 4),
                        "keep_frac": 0.0, "loss": None, "gn": 0.0})
            if step % 10 == 0:
                json.dump(log, open(log_path, "w", encoding="utf-8"),
                          ensure_ascii=False, indent=1)
            continue
        # token-level 归一分母 = 全批 completion token 数
        total_tok = sum(max(len(ids), 1) for _, ids, _ in seqs)
        # 微批前向+反向(T_total 为全批常数, 各微批直接 backward, 不除 accum)
        opt.zero_grad()
        loss_v = None
        for b0 in range(0, len(seqs), args.micro):
            chunk = seqs[b0:b0 + args.micro]
            rows, comp_pos, tgt, adv_flat = [], [], [], []
            for rec, ids, a in chunk:
                pids = tok(rec["views"]["nl"] + STEPS_MARK)["input_ids"]
                full = pids + list(ids)   # completion<=max_new, 无需截断
                ri = len(rows)
                rows.append(full)
                L = len(pids)
                for j in range(L, len(full)):
                    comp_pos.append((ri, j - 1))   # 位置 j-1 预测 token j
                    tgt.append(full[j])
                adv_flat.extend([a] * (len(full) - L))
            T = max(len(x) for x in rows)
            ids_t = torch.full((len(rows), T), eos, dtype=torch.long)
            att_t = torch.zeros(len(rows), T, dtype=torch.long)
            for i, x in enumerate(rows):
                ids_t[i, :len(x)] = torch.tensor(x)
                att_t[i, :len(x)] = 1
            h = m.model(input_ids=ids_t.to(device),
                        attention_mask=att_t.to(device)).last_hidden_state
            pos0 = torch.tensor([p[0] for p in comp_pos], device=device)
            pos1 = torch.tensor([p[1] for p in comp_pos], device=device)
            sel = head_w(h[pos0, pos1]).float()
            tg = torch.tensor(tgt, device=device)
            lp = torch.log_softmax(sel, -1).gather(1, tg[:, None]).squeeze(1)
            adv_t = torch.tensor(adv_flat, device=device).float()
            # token-level: -sum(A*logp)/total_tok
            loss = -(adv_t * lp).sum() / total_tok
            loss.backward()
            loss_v = float(loss) if loss_v is None else loss_v
        if not math.isfinite(loss_v):
            raise RuntimeError(f"NaN@step{step}")
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        lr_now = args.lr * min(1.0, step / args.warmup)
        for gp in opt.param_groups:
            gp["lr"] = lr_now
        opt.step()
        log.append({"step": step, "reward_mean": round(reward_mean, 4),
                    "corr_rate": round(corr / (len(recs_b) * args.group), 4),
                    "keep_frac": round(keep_frac / len(recs_b), 3),
                    "loss": round(loss_v, 5), "gn": round(gn, 3)})
        if step % 5 == 0:
            print(f"[e1] step{step}/{args.steps} rew={reward_mean:.3f} "
                  f"corr={corr}/{len(recs_b)*args.group} "
                  f"keep={keep_frac}/{len(recs_b)} loss={loss_v:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if step % 10 == 0:
            json.dump(log, open(log_path, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        if step % args.save_every == 0 or step == args.steps:
            torch.save({n: p.detach().clone().cpu()
                        for n, p in m.named_parameters() if p.requires_grad},
                       os.path.join(out_dir, f"grpo_step{step}.pt"))
            json.dump(log, open(log_path, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
    # 终档: grpo_final.pt + F0_lora.pt(评测工具路径兼容)
    final_sd = {n: p.detach().clone().cpu()
                for n, p in m.named_parameters() if p.requires_grad}
    torch.save(final_sd, os.path.join(out_dir, "grpo_final.pt"))
    torch.save(final_sd, os.path.join(out_dir, "F0_lora.pt"))
    print(f"[e1] seed{seed} 完成 {args.steps} 步 ({time.time()-t0:.0f}s) "
          f"-> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
