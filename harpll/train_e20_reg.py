# -*- coding: utf-8 -*-
"""E20: 2D+D4 主干 LoRA + 四邻距离回归头联合微调 + Margin(Hydrogen 2026-12-15 裁定 (a))。

规格(逐条对应 Hydrogen 原文):
  1) 基座/数据/配方同 E18-ce-margin:Qwen3.5-0.8B + LoRA r16/α32、mix_M50_d4_g2d、
     --view nl_grid2d、6 ep、lr 1e-4、warmup 20、ctx 2048、micro 1(accum 8)、
     episode_order、seed 20261113。
  2) 网络结构:在与 train_e18_soft 相同的 pred_pos(T1 动作 token 前一位置的末层隐状态 h,
     已过最终 RMSNorm)上挂 `reg_head = nn.Linear(h_dim, 4)`,输出通道顺序 ("U","D","L","R"),
     直接吃 h.float() —— 不做均值方差标准化。
     **reg_head 与 LoRA 参数一起放进同一个 AdamW(lr=1e-4)**(距离回归梯度回传进主干 LoRA;
     区别于 E13 的"冻结主干换头")。保存 F0_lora.pt 与 F0_reg_head.pt。
  3) 目标:对每个合法动作 a ∈ A_legal(s):
        ΔD(s,a) = D(δ(s,a)) − D(s)     (env.bfs 到终点距离;最优 −1、绕步 ≥+1;
                                         不可达取 12.0;clamp(-2.0, 12.0);非法动作 mask=0)
     主损失/Margin 同 E18-ce-margin(use_soft=False,γ=2.0,λ_m=0.5);
     L_reg = ((pred - tgt)**2 * legal_mask).sum() / legal_mask.sum().clamp(min=1);
     总损失 L = CE_mean_per_token + 0.5 * L_margin + 0.2 * L_reg。

用法(VPS):
  python -m harpll.train_e20_reg --data data/mix_M50_d4_g2d --out out_e20/R \
      --view nl_grid2d --epochs 6 --ctx 2048 --micro-batch 1
本地零 GPU 自检:
  python -m harpll.train_e20_reg --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll.o1_gate2 import HF_DIR, inject_lora
from harpll.soft_target import ACTIONS
from harpll.t1_value import T1Env, _a_ids, load_tok
from harpll.train_e18_soft import (build_rows_e18, episode_order_e18,
                                   pad_batch, _soft_hinge)


# ---------------------------------------------------------------------------
# ΔD 目标

def delta_targets(rec):
    """沿 gold 路径,每步给 (tgt[4], mask[4]):合法动作的 ΔD 与合法 mask。

    方向顺序按 ACTIONS=("U","D","L","R")。最优=-1,绕步>=+1,不可达=12.0,
    clamp(-2,12);非法动作 mask=0。
    """
    env = T1Env(rec["params"])
    s = env.init_state()
    out = []
    for a in rec["answer"]["actions"]:
        d0 = env.bfs(s)
        legal = env.legal(s)
        tgt = [0.0] * 4
        mk = [0.0] * 4
        for i, x in enumerate(ACTIONS):
            if x not in legal:
                continue
            d1 = env.bfs(env.step(s, x))
            if d1 is None or d0 is None:
                dd = 12.0
            else:
                dd = float(d1 - d0)
            dd = max(-2.0, min(12.0, dd))
            tgt[i] = dd
            mk[i] = 1.0
        out.append((tgt, mk))
        s = env.step(s, a)
    return out


def attach_delta(rows):
    """给 build_rows_e18 的行挂上 rr['delta']: pred_pos -> (tgt4, mask4)。

    对齐:ann 的 key 升序 == gold 步顺序(pred_pos 随步数单调递增)。
    """
    n = 0
    for rr in rows:
        rr["delta"] = {}
        rec = rr["rec"]
        if rec.get("family") == "T1" and rr.get("ann"):
            tg = delta_targets(rec)
            ks = sorted(rr["ann"].keys())
            if len(ks) != len(tg):
                raise RuntimeError(f"delta 对齐失败 {rec.get('sample_id')}: "
                                   f"{len(ks)} vs {len(tg)}")
            for k, (t, m) in zip(ks, tg):
                rr["delta"][k] = (t, m)
            n += len(ks)
    print(f"[E20] delta 标注 {n} 步", flush=True)
    return rows


# ---------------------------------------------------------------------------
# loss

def batch_loss_e20(chunk, ids, att, msk, h, head_w, aid_t, reg_head,
                   gamma, lam, lam_d):
    """返回 (loss, ce_mean, hinge_mean, lreg, n_act)。

    与 train_e18_soft.batch_loss(use_soft=False) 相同(CE one-hot + hinge),
    再加 λ_d · MSE_legal(Δ̂, ΔD)。h 是 m.model(...).last_hidden_state (B,T,D)。
    """
    pos = msk.nonzero(as_tuple=True)
    sel = head_w(h[pos[0], pos[1]]).float()
    tgt = ids[:, 1:][pos]
    ce = F.cross_entropy(sel, tgt, reduction="none")
    T = ids.shape[1]
    flat_pos = (pos[0] * (T - 1) + pos[1]).tolist()
    p2i = {f: k for k, f in enumerate(flat_pos)}

    act_idx, sets_k, dlist = [], [], []
    for i, rr in enumerate(chunk):
        for p, (star, bad, gold) in rr["ann"].items():
            k = p2i.get(i * (T - 1) + p)
            if k is None:
                continue
            act_idx.append(k)
            sets_k.append((star, bad))
            dlist.append((rr.get("delta") or {}).get(p))
    if not act_idx:
        z = torch.zeros((), device=ce.device)
        return ce.mean(), ce.mean(), z, z, 0

    idx_t = torch.tensor(act_idx, device=ce.device, dtype=torch.long)
    a_sel = sel.index_select(0, idx_t)
    logp = F.log_softmax(a_sel, dim=-1)
    z4 = a_sel.index_select(1, aid_t)
    lp4 = logp.index_select(1, aid_t)

    hinges = []
    for k, (star, bad) in enumerate(sets_k):
        _, hi = _soft_hinge(z4[k], lp4[k], star, bad, gamma)
        hinges.append(hi)
    hinge_mean = torch.stack(hinges).mean()
    ce_mean = ce.mean()

    # 四邻回归头:在训练 pred_pos 的隐状态上预测 ΔD (直接吃 h.float())
    h_act = h[pos[0].index_select(0, idx_t),
              pos[1].index_select(0, idx_t)].float()           # (A,D)
    pred = reg_head(h_act)                                     # (A,4)
    tg = torch.zeros((len(dlist), 4), device=ce.device)
    mk = torch.zeros_like(tg)
    for j, d in enumerate(dlist):
        if d is None:
            continue
        tg[j] = torch.tensor(d[0], device=ce.device)
        mk[j] = torch.tensor(d[1], device=ce.device)
    if float(mk.sum()) > 0:
        lreg = (((pred - tg) ** 2) * mk).sum() / mk.sum().clamp(min=1)
    else:
        lreg = pred.new_zeros(())
    loss = ce_mean + lam * hinge_mean + lam_d * lreg
    return loss, ce_mean, hinge_mean, lreg, len(act_idx)


# ---------------------------------------------------------------------------

def train_arm(arm, seed, data_dir, tok, cfg, device):
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.train()
    inject_lora(m, r=cfg.lora_rank, alpha=cfg.lora_alpha)
    m = m.to(device)
    # 注意:reg_head 在 inject_lora 之后创建 → LoRA 初始化 RNG 与 E18-ce-margin 一致
    hdim = int(m.config.hidden_size)
    reg_head = nn.Linear(hdim, 4).to(device)
    lora_params = [p for p in m.parameters() if p.requires_grad]
    params = lora_params + list(reg_head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    head_w = getattr(m, "lm_head", None) or m.model.embed_tokens
    aid = _a_ids(tok)
    aid_t = torch.tensor([aid[a] for a in ACTIONS], device=device)

    out_dir = os.path.join(cfg.out, f"seed{seed}", cfg.cond)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    warmup, t0, step = 20, time.time(), 0
    log = []
    print(f"[E20:{arm}@{seed}] hdim={hdim} reg_head={sum(p.numel() for p in reg_head.parameters())} 参数 "
          f"lam={cfg.margin_lambda} gamma={cfg.margin_gamma} lam_d={cfg.lam_d}",
          flush=True)

    for ep in range(cfg.epochs):
        rows = build_rows_e18(data_dir, tok, "train", seed=1000 + ep,
                              view=(cfg.view or None),
                              ctx=(cfg.ctx or None))
        attach_delta(rows)
        order = episode_order_e18(rows, rng)
        micro = cfg.micro_batch or 1
        accum = 8 // micro
        opt.zero_grad()
        done = False
        for bi, i0 in enumerate(range(0, len(order), micro)):
            chunk = order[i0:i0 + micro]
            ids, att, msk = pad_batch(chunk, tok)
            ids, att, msk = ids.to(device), att.to(device), msk.to(device)
            h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            loss, ce_m, hi_m, lr_m, nact = batch_loss_e20(
                chunk, ids, att, msk, h, head_w, aid_t, reg_head,
                float(cfg.margin_gamma), float(cfg.margin_lambda),
                float(cfg.lam_d))
            (loss / accum).backward()
            if (bi + 1) % accum == 0 or i0 + micro >= len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                lr_now = cfg.lr * min(1.0, (step + 1) / warmup)
                for gp in opt.param_groups:
                    gp["lr"] = lr_now
                opt.step()
                opt.zero_grad()
                step += 1
                if not math.isfinite(float(loss)):
                    raise RuntimeError(f"NaN@E20@{arm}@seed{seed}@step{step}")
                if step % 20 == 0:
                    print(f"[E20:{arm}@{seed}] ep{ep + 1} step{step} "
                          f"loss={float(loss):.4f} ce={float(ce_m):.4f} "
                          f"hinge={float(hi_m):.4f} lreg={float(lr_m):.4f} "
                          f"nact={nact} ({time.time() - t0:.0f}s)", flush=True)
                    log.append({"step": step, "ep": ep + 1,
                                "loss": round(float(loss), 4),
                                "ce": round(float(ce_m), 4),
                                "hinge": round(float(hi_m), 4),
                                "lreg": round(float(lr_m), 4)})
                if cfg.max_steps and step >= cfg.max_steps:
                    done = True
                    break
        if cfg.max_steps and done:
            # 冒烟:打印两类参数的梯度范数(证明 LoRA 与 reg_head 都有非零 grad)
            gn_l = sum(float(p.grad.detach().norm()) for p in lora_params
                       if p.grad is not None)
            gn_h = float(reg_head.weight.grad.norm()) if reg_head.weight.grad is not None else 0.0
            print(f"[E20:smoke] lora_grad_norm={gn_l:.4f} head_grad_norm={gn_h:.4f} "
                  f"steps={step}", flush=True)
            break
        torch.save({n: p.detach().clone().cpu()
                    for n, p in m.named_parameters() if p.requires_grad},
                   os.path.join(out_dir, f"{cfg.cond}_lora_ep{ep + 1}.pt"))
        torch.save(reg_head.state_dict(),
                   os.path.join(out_dir, f"{cfg.cond}_reg_head_ep{ep + 1}.pt"))
        torch.cuda.empty_cache()
        print(f"[E20:{arm}@{seed}] ep{ep + 1}/{cfg.epochs} 完成 "
              f"({time.time() - t0:.0f}s)", flush=True)
    torch.save({n: p.detach().clone().cpu()
                for n, p in m.named_parameters() if p.requires_grad},
               os.path.join(out_dir, f"{cfg.cond}_lora.pt"))
    torch.save({"state_dict": reg_head.state_dict(), "dim": hdim, "mode": "reg"},
               os.path.join(out_dir, f"{cfg.cond}_reg_head.pt"))
    with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    print(f"[E20:{arm}@{seed}] 训练完成", flush=True)
    return m


# ---------------------------------------------------------------------------

def selftest():
    """零 GPU 自检:ΔD 标注正确性 + 合成前向/反向梯度路径 + 评测 prompt 对齐。"""
    tok = load_tok()
    recs = [json.loads(l) for l in
            open("data/ood_len3/samples.jsonl", encoding="utf-8")]
    t1 = [r for r in recs if r.get("family") == "T1"][:30]
    from harpll.render_grid2d import grid_text
    for r in t1:
        if "nl_grid2d" not in r["views"]:
            r["views"]["nl_grid2d"] = grid_text(r["params"])
    tmp = tempfile.mkdtemp(prefix="e20st_")
    with open(os.path.join(tmp, "samples.jsonl"), "w", encoding="utf-8") as f:
        for r in t1:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    split = t1[0]["split_role"]
    rows = build_rows_e18(tmp, tok, split, seed=1, view="nl_grid2d", ctx=2048)
    attach_delta(rows)

    # 1) gold 步 ΔD == -1 必须 100% 命中 + legal 集合与 star 一致
    n_step = n_hit = n_mask = 0
    for rr in rows:
        if rr["rec"].get("family") != "T1":
            continue
        for k, (star, bad, gold) in rr["ann"].items():
            tgt, mk = rr["delta"][k]
            n_step += 1
            n_hit += int(abs(tgt[gold] + 1.0) < 1e-9)
            # star == {i: mask[i]==1 and tgt[i]==-1}
            star_from_t = {i for i in range(4) if mk[i] == 1.0 and tgt[i] == -1.0}
            assert set(star) == star_from_t, (rr["rec"]["sample_id"], k, star, tgt, mk)
            for i in range(4):
                if mk[i] == 1.0:
                    n_mask += 1
                    assert -2.0 <= tgt[i] <= 12.0
    print(f"[selftest] gold 步 ΔD==−1 命中 {n_hit}/{n_step}; 合法动作条目 {n_mask}")
    assert n_hit == n_step and n_step > 0

    # 2) 合成前向/反向: h 与 reg_head 都要拿到非零梯度; 且 L_reg 数值对得上
    torch.manual_seed(0)
    D = 8
    chunk = [{"seq": [1, 2, 3, 4, 5], "n_cpl": 3,
              "ann": {1: ((0,), (1, 2, 3), 0)},
              "delta": {1: ([-1.0, 2.0, 4.0, 6.0], [1.0, 1.0, 1.0, 1.0])}}]

    class Tok0:
        eos_token_id = 7

    ids, att, msk = pad_batch(chunk, Tok0())
    head_w = nn.Linear(D, 8)
    reg_head = nn.Linear(D, 4)
    h = torch.randn(1, 5, D, requires_grad=True)
    aid_t = torch.tensor([0, 1, 2, 3])
    loss, ce_m, hi_m, lr_m, nact = batch_loss_e20(
        chunk, ids, att, msk, h, head_w, aid_t, reg_head, 2.0, 0.5, 0.2)
    loss.backward()
    assert h.grad is not None and float(h.grad.norm()) > 0, "h 无梯度"
    assert reg_head.weight.grad is not None and float(reg_head.weight.grad.norm()) > 0, "reg_head 无梯度"
    assert nact == 1
    # L_reg 数值验证(用同一 pred/tgt 手算)
    with torch.no_grad():
        pred = reg_head(h[:, 1, :].float())
        tg = torch.tensor([[-1.0, 2.0, 4.0, 6.0]])
        exp = (((pred - tg) ** 2).mean()).item()
    assert abs(float(lr_m) - exp) < 1e-5, (float(lr_m), exp)
    print(f"[selftest] 合成前向/反向 OK: h.grad={float(h.grad.norm()):.3f} "
          f"reg.grad={float(reg_head.weight.grad.norm()):.3f} lreg={float(lr_m):.4f}")

    # 3) 评测 prompt 对齐: 不补尾空格的 prompt == 训练前缀(逐 token 相同)
    from harpll.o1_cot import STEPS_MARK, ANS_MARK, cot_lines
    from harpll.t1_value import state_text
    from harpll import pilot as cpu_pilot
    r = [x for x in recs if x.get("family") == "T1"][0]
    if "nl_grid2d" not in r["views"]:
        r["views"]["nl_grid2d"] = grid_text(r["params"])
    lines = cot_lines(r, 1)
    train_text = r["views"]["nl_grid2d"] + STEPS_MARK + "\n".join(lines) + "\n" \
        + ANS_MARK + cpu_pilot.answer_text(r)
    enc = tok(train_text, return_offsets_mapping=True)
    tids = enc["input_ids"]
    ch = train_text.index("第1步: ") + len("第1步:")
    ti = next(i for i, (a, b) in enumerate(enc["offset_mapping"])
              if a <= ch < b)
    p_pre = state_text(r, [], view="nl_grid2d") + "第1步:"
    assert tok(p_pre)["input_ids"] == tids[:ti], "pre prompt 与训练前缀不一致"
    p_last = state_text(r, [], view="nl_grid2d") + "第1步: "
    assert tok(p_last)["input_ids"] == tids[:ti] + [220], "last prompt 结构变了"
    print(f"[selftest] 评测 prompt(prompt 对齐) OK: 训练 pred_pos 前缀 {ti} tokens;"
          f" 带空格 prompt = 前缀+[220]")
    print("[selftest] PASS")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mix_M50_d4_g2d")
    ap.add_argument("--out", default="out_e20/R")
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--view", default="nl_grid2d")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--margin-gamma", type=float, default=2.0)
    ap.add_argument("--margin-lambda", type=float, default=0.5)
    ap.add_argument("--lam-d", type=float, default=0.2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--selftest", action="store_true")
    cfg = ap.parse_args(argv)
    if cfg.selftest:
        selftest()
        return
    tok = load_tok()
    arm = "reg"
    print(f"[E20] device={cfg.device} data={cfg.data} out={cfg.out} "
          f"view={cfg.view} gamma={cfg.margin_gamma} lam={cfg.margin_lambda} "
          f"lam_d={cfg.lam_d}", flush=True)
    train_arm(arm, cfg.seed, cfg.data, tok, cfg, cfg.device)


if __name__ == "__main__":
    main()
