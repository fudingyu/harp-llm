# -*- coding: utf-8 -*-
"""v4 ③:E2 = D1(CoT-SFT) + λ·步级状态对齐 JEPA。

设计(冻结 v4 §③):
  repr  = 每个步骤行末位 token 的 hidden(有上下文:完整题目序列的前向)
  target= 该步执行后状态子句文本的独立 no-grad 前向末位 hidden
          T1 "走后位置=(r,c)" / T2 "转移后各容器量=(...)" / T4 "x0=9,x1=7"
  ★ 靶子不能是序列前缀自身:因果注意力下 prefix 的 hidden = 当前 hidden
    的 stop-grad 拷贝 → 损失退化为恒等映射(E2 设计审计 2026-11-17)。
  loss = CE(完成区) + 0.5 * mean_k normMSE(head(repr_k), target_k)
  预测头 NPredT(d→d→d) 训练后丢弃(推理参数量前提不变)。
步边界索引:build_rows_cot_positions()(已验证 463/463 单调+人工核对)。
用法: ./.venv-rocm/Scripts/python.exe -m harpll.o1_e2 --seeds 20261113
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .o1_gate2 import inject_lora, HF_DIR, ANS_MARK
from .o1_matrix import NPredT, norm_mse
from .o1_cot import cot_lines, batch_pad, gen_eval, eval_splits, CTX
from . import pilot as cpu_pilot
from . import t4_program
from .vk_pilot import VIEWS

LAM = 0.5  # v4 §③ 冻结(沿用 v1)


def state_clauses(rec: dict) -> list[str]:
    """每步执行后的状态子句(独立文本,无上下文)。"""
    fam, a = rec["family"], rec["answer"]
    if fam == "T1":
        r, c = rec["params"]["start"]
        dm = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
        out = []
        for act in a["actions"]:
            dr, dc = dm[act]
            r, c = r + dr, c + dc
            out.append(f"走后位置=({r},{c})")
        return out
    if fam == "T2":
        st = list(rec["params"]["init"])
        out = []
        for i, j, amt in a["ops"]:
            st[i] -= amt
            st[j] += amt
            out.append(f"转移后各容器量=({','.join(map(str, st))})")
        return out
    if fam == "T4":
        _, trace, _, _ = t4_program.interpret(rec["params"]["prog"])
        return [",".join(f"{k}={v}" for k, v in e["vars"].items()) or "空"
                for e in trace]
    raise KeyError(fam)


def build_rows_stepjepa(data_dir, tok, split_role, seed=0):
    """D1 格式行 + 每步行末位 token 索引 + 状态子句文本。

    返回 [(ids, n_cpl, v, rec, step_pos, clauses)]。
    """
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split_role]
    rng = np.random.default_rng(seed)
    rows = []
    for r in pool:
        v = rng.choice(VIEWS)
        head = r["views"][v]
        lines = cot_lines(r)
        if not lines:
            mid, pos, cl = "", [], []
        else:
            mid = "\n步骤：\n" + "\n".join(lines) + "\n"
            head_len = len(tok(head)["input_ids"])
            prefix = head + "\n步骤：\n"
            pos, cl = [], []
            for k, line in enumerate(lines, 1):
                prefix += line + ("\n" if k < len(lines) else "")
                pos.append(len(tok(prefix)["input_ids"]) - 1)
            cl = state_clauses(r)
        text = head + mid + ANS_MARK + cpu_pilot.answer_text(r)
        ids = tok(text)["input_ids"] + [tok.eos_token_id]
        # 完成区 = head 之后;左截断只截 head(完成区完整)
        n_cpl = len(ids) - len(tok(head)["input_ids"])
        seq = ids[-CTX:]
        n_cpl = min(n_cpl, len(seq) - 2)
        if len(ids) > CTX:
            pos, cl = [], []  # 截断样本的步坐标失准,跳过其 JEPA 项
        rows.append((seq, n_cpl, v, r, pos, cl))
    return rows


@torch.no_grad()
def target_repr_batch(m, texts, tok, device):
    """状态子句文本批量的 no-grad 末位 hidden。[N, d]"""
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    enc = tok(texts, return_tensors="pt", padding=True)
    ids = enc["input_ids"].to(device)
    att = enc["attention_mask"].to(device)
    lens = att.sum(1) - 1
    h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
    return h[torch.arange(h.size(0)), lens]


def train_e2(seed, data_dir, tok, cfg, device, resume_from=0):
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.train()
    inject_lora(m)
    m = m.to(device)
    d = m.config.get_text_config().hidden_size
    head = NPredT(d).to(device).float()  # 预测头 fp32(训练精度)
    params = [p for p in m.parameters() if p.requires_grad] + \
        list(head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    head_w = getattr(m, "lm_head", None) or m.model.embed_tokens

    rng = np.random.default_rng(seed)
    warmup, log, step, t0 = 20, [], 0, time.time()
    # 断点续训(TheRock HIP 长程崩溃保险,11-17):载 LoRA+预测头
    if resume_from > 0:
        sd = torch.load(os.path.join(
            getattr(cfg, "ckpt_dir", os.path.join(cfg.out, f"seed{seed}", "E2")),
            f"E2_lora_ep{resume_from}.pt"), map_location="cpu")
        msd = dict(m.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                if k in msd:
                    msd[k].copy_(v)
                elif k.startswith("head."):
                    getattr(head, k[5:]).copy_(v)
        print(f"[E2@{seed}] resume from ep{resume_from}", flush=True)
    for ep in range(resume_from, cfg.epochs):
        rows = build_rows_stepjepa(data_dir, tok, "train", seed=1000 + ep)
        micro = 2 if max(len(x[0]) for x in rows) > 320 else 4
        accum = 8 // micro
        order = rng.permutation(len(rows))
        opt.zero_grad()
        for bi, i0 in enumerate(range(0, len(order), micro)):
            chunk = [rows[j] for j in order[i0:i0 + micro]]
            ids, att, msk = batch_pad([(x[0], x[1], x[2], x[3])
                                       for x in chunk], tok)
            ids, att, msk = ids.to(device), att.to(device), msk.to(device)
            h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            logits = head_w(h[:, :-1])
            pos = msk.nonzero(as_tuple=True)
            sel = logits[pos[0], pos[1]].float()
            tgt = ids[:, 1:][pos]
            ce = torch.nn.functional.cross_entropy(
                sel, tgt, reduction="sum") / msk.sum().clamp(min=1)
            # 步级 JEPA:repr@步行末位 vs 状态子句独立前向
            pairs_r, pairs_t = [], []
            for b, (seq, na, v, r, spos, cls) in enumerate(chunk):
                for p, cl in zip(spos, cls):
                    if p < h.size(1):
                        pairs_r.append(h[b, p])
                        pairs_t.append(cl)
            jloss = torch.tensor(0.0, device=device)
            if pairs_r:
                # 步级 JEPA 的核心前提审计: repr@步末 与 状态子句 表示必须
                # 线性可分地对齐(否则 λ·MSE 只是噪声梯度)。先测 E1 式线性
                # 可读性: 基座(未训练)对子句 hidden 上做 ridge → 余弦相似度。
                tvecs = target_repr_batch(m, pairs_t, tok, device)
                R = torch.stack(pairs_r).float()
                jloss = norm_mse(head(R), tvecs.float())
                if step % 100 == 0 and step > 0:
                    with torch.no_grad():
                        cos = torch.nn.functional.cosine_similarity(
                            head(R), tvecs.float(), dim=-1).mean().item()
                        print(f"[E2@{seed}] probe@step{step} "
                              f"head_cos={cos:.3f} jepa={float(jloss):.4f}",
                              flush=True)
            loss = ce + LAM * jloss
            (loss / accum).backward()
            if (bi + 1) % accum == 0 or i0 + micro >= len(order):
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                lr_now = cfg.lr * min(1.0, (step + 1) / warmup)
                for gp in opt.param_groups:
                    gp["lr"] = lr_now
                opt.step()
                opt.zero_grad()
                step += 1
                if not math.isfinite(float(loss)):
                    raise RuntimeError(f"NaN@E2@seed{seed}@step{step}")
                log.append({"step": step, "loss": round(float(loss), 4),
                            "ce": round(float(ce), 4),
                            "jepa": round(float(jloss), 4)})
            if step % 20 == 0 and (bi + 1) % accum == 0:
                print(f"[E2@{seed}] ep{ep+1} step{step} ce={float(ce):.3f} "
                      f"jepa={float(jloss):.4f} ({time.time()-t0:.0f}s)",
                      flush=True)
        ckpt = {n: p.detach().clone().cpu()
                for n, p in m.named_parameters() if p.requires_grad}
        ckpt.update({f"head.{n}": p.detach().clone().cpu()
                     for n, p in head.named_parameters()})
        torch.save(ckpt, os.path.join(
            getattr(cfg, "ckpt_dir", os.path.join(cfg.out, f"seed{seed}", "E2")),
            f"E2_lora_ep{ep+1}.pt"))
        print(f"[E2@{seed}] ep{ep+1}/{cfg.epochs} 完成 "
              f"({time.time()-t0:.0f}s)", flush=True)
    return m, log


def cosine_probe(X, Y, loocv=True):
    """线性可读性: ridge Y≈XW(列标准化), 返回逐样本余弦均值。
    E3 纪律: 小样本必须 LOO——全量 ridge 会把噪声当信号(shuf 也 0.57)。
    loocv=True 时用留一法预测(精确解, 免迭代)。
    ★维度警示(合成标定 2026-11-17): d=896 时 n=150 弱信号 real 0.311 vs shuf
    0.287(差 +0.024,灵敏度不足);n=3000 时 real 0.983 vs shuf −0.012,纯噪声
    0.001——步级对数天然 ~3000/ep,n≫d 后探针可靠。审计必须全量对数+shuf 对照。
    ★dtype: bf16 基座 hidden 须先 .float()(VPS 首跑崩于 solve dtype 不匹配)。"""
    X = (X - X.mean(0, keepdim=True)).float()
    Y = (Y - Y.mean(0, keepdim=True)).float()
    Xs = X / X.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    Ys = Y / Y.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    d = Xs.shape[1]
    I = torch.eye(d, dtype=Xs.dtype, device=Xs.device)
    A = Xs.T @ Xs + 1e-3 * I
    W = torch.linalg.solve(A, Xs.T @ Ys)
    if not loocv:
        return float(torch.nn.functional.cosine_similarity(
            Xs @ W, Ys, dim=-1).mean())
    # LOO 精确解: h_i = x_i^T A^-1 x_i, β_(-i) = β - (A^-1 x_i e_i)/(1-h_i)
    Ainv = torch.linalg.inv(A)
    h = (Xs @ Ainv * Xs).sum(1).clamp(min=1e-6)          # leverage
    resid = (Ys - Xs @ W) / (1 - h).unsqueeze(1)          # LOO 残差
    pred_loo = Ys - resid                                 # LOO 预测
    return float(torch.nn.functional.cosine_similarity(
        pred_loo, Ys, dim=-1).mean())


def audit_step_alignment(data_dir, tok, m, device):
    """E1/E2 式审计(2026-11-17):
      A. 基座(未训练)步末 repr → 状态子句 repr 线性可读性(LOO ridge)
      B. 基座 repr → gold 步骤文本本身的可读性(上界参照)
    若 A 显著低于随机标签对照或接近 0 → 步级 JEPA 无增量空间(与 v1 同机制)。
    """
    from harpll.o1_cot import build_rows
    rows = build_rows_stepjepa(data_dir, tok, "train", seed=1000)
    m.eval()
    Rs, Ts, golds = [], [], []
    with torch.no_grad():
        for seq, na, v, r, spos, cls in rows:
            if not spos:
                continue
            ids = torch.tensor([seq]).to(device)
            h = m.model(input_ids=ids).last_hidden_state[0]
            for p, cl in zip(spos, cls):
                if p < h.size(0):
                    Rs.append(h[p].float().cpu())
                    Ts.append(cl)
    # 子句 hidden: 独立 no-grad 前向
    tvecs = []
    with torch.no_grad():
        for i in range(0, len(Ts), 32):
            tvecs.append(target_repr_batch(m, Ts[i:i+32], tok, device).cpu())
    tvecs = torch.cat(tvecs).float()
    R = torch.stack(Rs).float()
    print(f"[audit] 步级对数: {R.shape[0]} (T1/T2/T4 混合)")
    # A: ridge(LOO)+随机打乱 Y 行对照(同维同 n)
    cs_real = cosine_probe(R, tvecs)
    perm = torch.randperm(R.size(0))
    cs_shuf = cosine_probe(R, tvecs[perm])
    # B: raw 配对余弦(管道自检: 同句两次前向应≈1)
    same = torch.nn.functional.cosine_similarity(R, tvecs, dim=-1).mean().item()
    print(f"[audit] ridge LOO cos(real)={cs_real:.3f} cos(shuf)={cs_shuf:.3f} "
          f"raw_pair_cos={same:.3f}")
    res = {"n_pairs": int(R.shape[0]), "ridge_cos_real": round(cs_real, 4),
           "ridge_cos_shuf": round(cs_shuf, 4),
           "raw_pair_cos": round(same, 4),
           "verdict": ("ALIGNED(有增量空间)" if cs_real - cs_shuf > 0.1 else
                       "NOT_ALIGNED(与 v1 同机制,JEPA 增量≈0)")}
    print("[audit] verdict:", res["verdict"])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--out", default="out/o1_e2_v1")
    ap.add_argument("--seeds", default="20261113")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--audit-only", action="store_true",
                    help="只做对齐审计(A/B), 不训练")
    ap.add_argument("--resume-from", type=int, default=0,
                    help="只从第 N+1 epoch 续训(载 E2_lora_ep{N}.pt;"
                         "TheRock HIP 长程崩溃保险,同 o1_cot)")
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    os.makedirs(args.out, exist_ok=True)
    if args.audit_only:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
        m = m.to(device).eval()
        res = audit_step_alignment(args.data, tok, m, device)
        with open(os.path.join(args.out, "audit.json"), "w",
                  encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("[audit] →", os.path.join(args.out, "audit.json"))
        return
    splits = eval_splits(args.data)
    for seed_s in args.seeds.split(","):
        seed = int(seed_s)
        out_dir = os.path.join(args.out, f"seed{seed}", "E2")
        os.makedirs(out_dir, exist_ok=True)
        eval_json = os.path.join(out_dir, "eval.json")
        if os.path.exists(eval_json):
            print(f"[e2] E2@{seed} 已完成,跳过", flush=True)
            continue
        m, log = train_e2(seed, args.data, tok, args, device,
                          resume_from=args.resume_from)
        torch.save({n: p.detach().clone().cpu()
                    for n, p in m.named_parameters() if p.requires_grad},
                   os.path.join(out_dir, "E2_lora.pt"))
        with open(os.path.join(out_dir, "train_log.json"), "w",
                  encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False)
        m.eval()
        ev = {"eval": {}, "train_log_tail": log[-50:]}
        for sp, pool in splits.items():
            for r in pool:
                r["_cot"] = True
            ev["eval"][sp] = gen_eval(m, tok, pool, 220, device)
            print(f"[E2@{seed}] {sp}: {ev['eval'][sp]['success']}", flush=True)
        with open(eval_json, "w", encoding="utf-8") as f:
            json.dump(ev, f, ensure_ascii=False, indent=2)
        print(f"[e2] E2@{seed} eval → {eval_json}", flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
