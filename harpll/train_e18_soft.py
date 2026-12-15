# -*- coding: utf-8 -*-
"""E18 损失改造训练器(Hydrogen Q3 规格,2026-12-15 收到原文)。

Hydrogen 原文要点:
  1) 并列最优平分:在 `{act}` token 位置,取 A*(s) = 合法且 bfs(next)==bfs(cur)-1;
     用均匀软目标 q(a)=1/|A*(s)|(全词表目标仅在 A* 上平分,或仅在合法动作 token IDs
     上归一化;不做不对称加权)。
  2) Margin 项:L_margin(s) = 1/(|A*||A_bad|) Σ_{a*∈A*, a-∈A_legal\\A*} max(0, γ-(z_a*-z_a-))
     γ=2.0,λ_m=0.5 叠加到主 CE 上;作用范围 = 全状态的所有合法非最优动作
     (不单独放大诱饵态,避免重演实验 7 的梯度失衡)。
  3) 不做位置加权:其余 token 仍是普通单热 CE,w=1,分母仍是完成区 token 总数。
  4) 对照臂 = 同数据、同表征、纯单热 CE 基座(= E17)。

实现口径(已写进 docs/PREREG-E18-LOSS-2026-12-15.md):
  - 软目标取"全词表目标仅在 A* 上平分":动作位置 loss = -mean_{a∈A*} log softmax_vocab(z)[aid_a],
    与现有单热 CE 仅差目标分布(分母/权重完全不变,最干净的单变量)。
  - 其余完成区位置照旧单热 CE。
  - loss = CE_mean_per_token + λ_m * mean_{动作位置}(L_margin(s))
    其中动作位置按批内全部动作位置等权平均。
  - --margin-lambda 0 → 软目标臂(soft only);0.5 → 软目标+Margin 臂。

用法(VPS):
  python -m harpll.train_e18_soft --data data/mix_M50_d4_g2d --out out_e18/soft \
      --view nl_grid2d --epochs 6 --ctx 2048 --micro-batch 1 --margin-lambda 0
  python -m harpll.train_e18_soft ... --out out_e18/margin --margin-lambda 0.5
本地自检(零 GPU,不加载模型):
  python -m harpll.train_e18_soft --selftest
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
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll.o1_cot import (ANS_MARK, STEPS_MARK, build_rows, cot_lines)
from harpll.o1_gate2 import HF_DIR, inject_lora
from harpll.soft_target import ACTIONS, locate_action_tokens
from harpll.t1_value import _a_ids, load_tok


def episode_order_e18(rows, rng):
    """与 o1_cot.episode_order 相同算法(模板均衡交织),输入是 dict 行。"""
    by_tpl = {}
    for rr in rows:
        by_tpl.setdefault(rr["rec"]["template_id"], []).append(rr)
    for k in by_tpl:
        rng.shuffle(by_tpl[k])
    order, tpls = [], sorted(by_tpl)
    live = {k: list(by_tpl[k]) for k in tpls}
    while any(live[k] for k in tpls):
        k_order = list(tpls)
        rng.shuffle(k_order)
        for k in k_order:
            if live[k]:
                order.append(live[k].pop())
    return order


def build_rows_e18(data_dir, tok, split_role, seed, view=None, ctx=None):
    """调用 o1_cot.build_rows(同配方),再为每行挂动作-位置标注。

    ann: dict[pred_pos] = (star_idx_tuple, bad_idx_tuple, gold_idx)
      pred_pos 是"预测动作 token 的隐状态位置"(= 动作 token 下标 − 1,因果 LM 口径)。
    """
    rows = build_rows(data_dir, tok, split_role, fmt="cot", seed=seed,
                      view=view, ctx=ctx)
    out = []
    n_t1 = n_ann = n_miss = 0
    for seq, n_cpl, v, r in rows:
        ann = {}
        if view and r.get("family") == "T1" and v != view:
            raise RuntimeError(
                f"视角静默回退:{r.get('sample_id')} v={v} want={view}")
        if r.get("family") == "T1" and not r["answer"].get("unreachable"):
            n_t1 += 1
            info, ids_txt, text = locate_action_tokens(r, tok, view=v)
            full = ids_txt + [tok.eos_token_id]
            off = len(full) - len(seq)
            if off < 0:
                off = 0
            if seq != full[off:]:
                raise RuntimeError(
                    f"seq/token 对不上: {r.get('sample_id')} "
                    f"len(seq)={len(seq)} len(full)={len(full)} off={off}")
            steps = len(r["answer"].get("actions") or [])
            if len(info) != steps:
                n_miss += steps - len(info)
            for ti, (star, bad, gold) in info.items():
                p = ti - 1 - off
                if 0 <= p < len(seq) - 1:
                    ann[p] = (tuple(star), tuple(bad), gold)
            n_ann += len(ann)
        out.append({"seq": seq, "n_cpl": n_cpl, "v": v, "rec": r, "ann": ann})
    if n_miss:
        raise RuntimeError(f"[E18] 动作 token 定位漏了 {n_miss} 步(禁止静默)")
    print(f"[E18] rows={len(out)} T1={n_t1} 动作位置标注={n_ann}", flush=True)
    return out


def pad_batch(chunk, tok):
    """与 o1_cot.batch_pad 同构,输入是 dict 行。"""
    eos = tok.eos_token_id
    T = max(len(r["seq"]) for r in chunk)
    ids = torch.full((len(chunk), T), eos, dtype=torch.long)
    att = torch.zeros((len(chunk), T), dtype=torch.long)
    msk = torch.zeros((len(chunk), T - 1))
    for i, r in enumerate(chunk):
        seq = r["seq"]
        L = len(seq)
        ids[i, :L] = torch.tensor(seq)
        att[i, :L] = 1
        msk[i, L - 1 - r["n_cpl"]:L - 1] = 1.0
    return ids, att, msk


def _soft_hinge(z4, lp4, star, bad, gamma):
    """单个动作位置的 (软目标 CE, 成对 hinge)。z4/lp4 为四个动作 token 的
    logits / log-probs(ACTIONS 顺序)。"""
    st = list(star)
    bd = list(bad)
    soft = -lp4[st].mean()
    if bd:
        cross = z4[st].unsqueeze(1) - z4[bd].unsqueeze(0)
        hinge = F.relu(gamma - cross).mean()
    else:
        hinge = z4.new_zeros(())
    return soft, hinge


def batch_loss(chunk, ids, att, msk, h, head_w, aid_t, gamma, lam,
               use_soft=True):
    """返回 (loss, ce_mean, hinge_mean, n_act)。

    use_soft=True :动作位置用并列最优均匀软目标(E18-soft / E18-margin);
    use_soft=False:动作位置仍用 one-hot CE,只叠 margin(E18-ce-margin 臂)。
    """
    pos = msk.nonzero(as_tuple=True)
    sel = head_w(h[pos[0], pos[1]]).float()
    tgt = ids[:, 1:][pos]
    ce = F.cross_entropy(sel, tgt, reduction="none")
    T = ids.shape[1]
    flat_pos = (pos[0] * (T - 1) + pos[1]).tolist()
    p2i = {f: k for k, f in enumerate(flat_pos)}

    act_idx, sets_k = [], []
    for i, rr in enumerate(chunk):
        for p, (star, bad, gold) in rr["ann"].items():
            k = p2i.get(i * (T - 1) + p)
            if k is None:
                continue
            act_idx.append(k)
            sets_k.append((star, bad))
    if not act_idx:
        return ce.mean(), ce.mean(), torch.zeros((), device=ce.device), 0

    idx_t = torch.tensor(act_idx, device=ce.device, dtype=torch.long)
    a_sel = sel.index_select(0, idx_t)          # (A, V)
    logp = F.log_softmax(a_sel, dim=-1)
    z4 = a_sel.index_select(1, aid_t)           # (A, 4)
    lp4 = logp.index_select(1, aid_t)           # (A, 4)

    softs, hinges = [], []
    for k, (star, bad) in enumerate(sets_k):
        so, hi = _soft_hinge(z4[k], lp4[k], star, bad, gamma)
        softs.append(so)
        hinges.append(hi)
    hinge_mean = torch.stack(hinges).mean()

    if use_soft:
        # 用软目标替换动作位置的 CE(其余位置不动;分母仍是完成区 token 总数)
        soft_vec = torch.stack(softs)
        ce_sum = ce.sum() - ce.index_select(0, idx_t).sum() + soft_vec.sum()
        ce_mean = ce_sum / ce.numel()
    else:
        ce_mean = ce.mean()
    return ce_mean + lam * hinge_mean, ce_mean, hinge_mean, len(act_idx)


def train_arm(arm, seed, data_dir, tok, cfg, device):
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.train()
    inject_lora(m, r=cfg.lora_rank, alpha=cfg.lora_alpha)
    m = m.to(device)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    head_w = getattr(m, "lm_head", None) or m.model.embed_tokens
    aid = _a_ids(tok)
    aid_t = torch.tensor([aid[a] for a in ACTIONS], device=device)

    out_dir = os.path.join(cfg.out, f"seed{seed}", cfg.cond)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    warmup, t0, step = 20, time.time(), 0
    log = []

    for ep in range(cfg.epochs):
        rows = build_rows_e18(data_dir, tok, "train", seed=1000 + ep,
                              view=(cfg.view or None),
                              ctx=(cfg.ctx or None))
        order = episode_order_e18(rows, rng)
        micro = cfg.micro_batch or 1
        accum = 8 // micro
        opt.zero_grad()
        for bi, i0 in enumerate(range(0, len(order), micro)):
            chunk = order[i0:i0 + micro]
            ids, att, msk = pad_batch(chunk, tok)
            ids, att, msk = ids.to(device), att.to(device), msk.to(device)
            h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            loss, ce_m, hi_m, nact = batch_loss(
                chunk, ids, att, msk, h, head_w, aid_t,
                float(cfg.margin_gamma), float(cfg.margin_lambda),
                use_soft=bool(getattr(cfg, "soft_target", 1)))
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
                    raise RuntimeError(
                        f"NaN@E18@{arm}@seed{seed}@step{step}")
                if step % 20 == 0:
                    print(f"[E18:{arm}@{seed}] ep{ep + 1} step{step} "
                          f"loss={float(loss):.4f} ce={float(ce_m):.4f} "
                          f"hinge={float(hi_m):.4f} nact={nact} "
                          f"({time.time() - t0:.0f}s)", flush=True)
                if step % 20 == 0:
                    log.append({"step": step, "ep": ep + 1,
                                "loss": round(float(loss), 4),
                                "ce": round(float(ce_m), 4),
                                "hinge": round(float(hi_m), 4)})
        torch.save({n: p.detach().clone().cpu()
                    for n, p in m.named_parameters() if p.requires_grad},
                   os.path.join(out_dir, f"{cfg.cond}_lora_ep{ep + 1}.pt"))
        torch.cuda.empty_cache()
        print(f"[E18:{arm}@{seed}] ep{ep + 1}/{cfg.epochs} 完成 "
              f"({time.time() - t0:.0f}s)", flush=True)
    torch.save({n: p.detach().clone().cpu()
                for n, p in m.named_parameters() if p.requires_grad},
               os.path.join(out_dir, f"{cfg.cond}_lora.pt"))
    with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    print(f"[E18:{arm}@{seed}] 训练完成", flush=True)
    return m


# ---------------------------------------------------------------------------

def selftest():
    """零 GPU 自检:标注对齐 + loss 数学。"""
    tok = load_tok()
    aid = _a_ids(tok)
    recs = [json.loads(l) for l in
            open("data/ood_len3/samples.jsonl", encoding="utf-8")]
    t1 = [r for r in recs if r.get("family") == "T1"][:12]
    from harpll.render_grid2d import grid_text
    for r in t1:
        if "nl_grid2d" not in r["views"]:
            r["views"]["nl_grid2d"] = grid_text(r["params"])
    tmp = tempfile.mkdtemp(prefix="e18st_")
    with open(os.path.join(tmp, "samples.jsonl"), "w", encoding="utf-8") as f:
        for r in t1:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    split = t1[0]["split_role"]
    rows = build_rows_e18(tmp, tok, split, seed=1, view="nl_grid2d", ctx=2048)

    n_chk = n_bad = 0
    for rr in rows:
        if rr["rec"].get("family") != "T1":
            continue
        ids, att, msk = pad_batch([rr], tok)
        gold_actions = rr["rec"]["answer"]["actions"]
        assert len(rr["ann"]) == len(gold_actions), \
            (rr["rec"]["sample_id"], len(rr["ann"]), len(gold_actions))
        for p, (star, bad, g) in rr["ann"].items():
            seq = rr["seq"]
            n_chk += 1
            ok = (seq[p + 1] == aid[ACTIONS[g]]) and (msk[0, p] == 1)
            if not ok:
                n_bad += 1
                print("  BAD", rr["rec"]["sample_id"], p, star, bad, g,
                      seq[p + 1], aid[ACTIONS[g]], float(msk[0, p]))
    print(f"[selftest] 标注对齐 {n_chk - n_bad}/{n_chk} (bad={n_bad})")
    assert n_bad == 0

    # 排序函数:dict 行也要能跑(与 o1_cot.episode_order 同算法)
    ordr = episode_order_e18(rows, np.random.default_rng(0))
    assert len(ordr) == len(rows)
    assert {id(x) for x in ordr} == {id(x) for x in rows}
    print("[selftest] episode_order_e18 通过")

    # loss 数学:V=4(动作 token id 0..3)
    z = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    lp = F.log_softmax(z, dim=-1)[0]
    so, hi = _soft_hinge(z[0], lp, (0,), (1, 2, 3), 2.0)
    assert abs(float(so) - float(-lp[0])) < 1e-6
    h_expect = torch.relu(2.0 - (z[0, 0] - z[0, torch.tensor([1, 2, 3])])).mean()
    assert abs(float(hi) - float(h_expect)) < 1e-6
    # tie: star={0,1}
    so2, hi2 = _soft_hinge(z[0], lp, (0, 1), (2,), 2.0)
    assert abs(float(so2) - float(-(lp[0] + lp[1]) / 2)) < 1e-6
    assert abs(float(hi2) - 1.5) < 1e-6   # relu(1)+relu(2) / 2
    # margin 已满足 → 0
    z3 = torch.tensor([3.0, 0.0, 0.0, 0.0])
    _, hi3 = _soft_hinge(z3, F.log_softmax(z3, dim=-1), (0,), (1, 2, 3), 2.0)
    assert float(hi3) == 0.0
    # 空 bad 集 → hinge 0
    _, hi4 = _soft_hinge(z[0], lp, (0,), (), 2.0)
    assert float(hi4) == 0.0
    print("[selftest] loss 数学 4 项通过")
    print("[selftest] PASS")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mix_M50_d4_g2d")
    ap.add_argument("--out", default="out_e18/soft")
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
    ap.add_argument("--soft-target", type=int, default=1, choices=[0, 1],
                    help="1=并列最优均匀软目标(E18);0=纯 one-hot CE 只叠 margin(E18-ce-margin)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--selftest", action="store_true")
    cfg = ap.parse_args(argv)
    if cfg.selftest:
        selftest()
        return
    tok = load_tok()
    arm = f"s{cfg.soft_target}_lam{cfg.margin_lambda:g}"
    print(f"[E18] device={cfg.device} data={cfg.data} out={cfg.out} "
          f"view={cfg.view} gamma={cfg.margin_gamma} lam={cfg.margin_lambda} "
          f"soft_target={cfg.soft_target}", flush=True)
    train_arm(arm, cfg.seed, cfg.data, tok, cfg, cfg.device)


if __name__ == "__main__":
    main()
