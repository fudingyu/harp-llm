# -*- coding: utf-8 -*-
"""O1 Gate 2:真实 LoRA-SFT(答案区 CE)+ 容量判据(token 口径)。

判据(preregistration v2 §⑤,O1-BASE-DECISION §4.2 token 重刻度):
  primitive 验证池(train 派生 60 条 × 4 视角)答案区 token 命中率(TF 前缀)
  ≥0.80 ⇒ 通过,进 preregistration v3;<0.80 ⇒ 0.8B 档出局(议 4B 豁免)。

训练:纯 NTP LoRA-SFT(B0 等价,无课程——预训练基座的标准 SFT 形态):
  全冻结 + LoRA r16/α32 于全部 *_proj 线性层(GDN in/out + 注意力 qkvo + MLP);
  3 epochs × 463,bs 8,AdamW lr 1e-4,warmup 20,clip 1.0;每 epoch 末测 prim TF。
评测:①prim pool TF(token+字符双口径) ②ood_comp 贪心生成 exact-match。

零安装:torch-CPU(已装)+transformers(已装);Vulkan 只负责推理侧(llama.cpp)。
用法:
  python -m harpll.o1_gate2 --out out/o1_gate2.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import pilot as cpu_pilot
from . import curriculum as curr
from .vk_pilot import VIEWS

HF_DIR = os.environ.get("HARP_HF_DIR") or r"C:\Users\fdy10\Downloads\LLM\Qwen3.5-0.8B-hf"
R, ALPHA = 16, 32.0


def lora_rank():
    """LoRA rank,可由 HARP_LORA_R 覆盖(默认 16=历史口径)。

    alpha 默认取 2*rank,保持 alpha/r 恒为 2(与历史 16/32 同比例),
    这样 r32 只改容量不改有效学习率缩放。"""
    return int(os.environ.get("HARP_LORA_R", "16"))


def lora_alpha():
    v = os.environ.get("HARP_LORA_ALPHA")
    return float(v) if v else 2.0 * lora_rank()


# v2:补全 GDN 注入面(v1 首跑 96 模块漏掉全部 18 层线性注意力=75% 层冻结,
# 渐近线 0.73 判负可能是注入面偏弱所致——判负必须用最强合理 SFT 形态)
TARGETS = ("in_proj", "q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj",
           "in_proj_qkv", "in_proj_z")
ANS_MARK = "\n答案："


class LoraLine(nn.Module):
    def __init__(self, base: nn.Linear, r=R, alpha=ALPHA):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        # LoRA 保持 fp32(训练精度),输入按需 cast——兼容 bf16 基座与 fp32 CPU
        return self.base(x) + self.scale * \
            (x.to(self.A.dtype) @ self.A.T @ self.B.T).to(x.dtype)


def inject_lora(model, targets=TARGETS, r=R, alpha=ALPHA):
    for p in model.parameters():
        p.requires_grad_(False)  # 先全冻结(混合架构部分层不匹配目标名)
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in targets:
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.rsplit(".", 1)[1], LoraLine(mod, r=r, alpha=alpha))
            n += 1
    return n


def build_rows(data_dir, tok, split_role, views=None, prim=False, seed=0):
    """返回 [(input_ids, n_ans, view)]。n_ans=答案区 token 数(含 EOS)。"""
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split_role]
    if prim:
        pool = [curr.primitive_rec(r) for r in pool]
    rng = np.random.default_rng(seed)
    rows = []
    for r in pool:
        vs = views if views is not None else [rng.choice(VIEWS)]
        for v in vs:
            text = r["views"][v] + ANS_MARK + cpu_pilot.answer_text(r)
            ids = tok(text)["input_ids"] + [tok.eos_token_id]
            # 答案区 = answer 正文 + EOS(不含"答案："标记——那是 prompt 的一部分)
            n_ans = len(tok(cpu_pilot.answer_text(r))["input_ids"]) + 1
            rows.append((ids[-420:], n_ans, v, r))
    return rows


def batch_rows(rows, tok, bs):
    """右 PAD 批。返回 ids/att/mask(答案区 CE 掩码,列=T-1 内)。"""
    T = max(len(r[0]) for r in rows)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(rows), T), pad, dtype=torch.long)
    att = torch.zeros(len(rows), T, dtype=torch.long)
    m = torch.zeros(len(rows), T - 1)
    for i, (seq, n_ans, _, _) in enumerate(rows):
        L = len(seq)
        ids[i, :L] = torch.tensor(seq)
        att[i, :L] = 1
        n_eff = max(0, min(n_ans, L - 1))
        if n_eff > 0:
            m[i, L - 1 - n_eff:L - 1] = 1.0
    return ids, att, m


@torch.no_grad()
def prim_tf_probe(model, tok, data_dir, seed, n_pool=60, bs=8, device="cpu"):
    """primitive 池 TF:答案区逐 token argmax 命中率(token 口径)+字符口径。"""
    rows = build_rows(data_dir, tok, "train", views=list(VIEWS), prim=True,
                      seed=20261113)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(recs := rows), size=min(n_pool * len(VIEWS), len(rows)),
                     replace=False)
    rows = [rows[i] for i in idx]
    hits_tok, hits_chr = [], []
    for i0 in range(0, len(rows), bs):
        chunk = rows[i0:i0 + bs]
        ids, att, m = batch_rows(chunk, tok, bs)
        ids, att, m = ids.to(device), att.to(device), m.to(device)
        out = model(input_ids=ids, attention_mask=att)
        lg = out.logits[:, :-1, :]
        tg = ids[:, 1:]
        pred = lg.argmax(-1)
        hit = (pred == tg) & (m > 0)
        for b, (seq, n_ans, _, rec) in enumerate(chunk):
            L = len(seq)
            cols = list(range(L - 1 - n_ans, L - 1))
            hits_tok += [bool(hit[b, c]) for c in cols]
            # 字符口径:decode 预测段 vs gold 答案段
            pred_ids = [int(pred[b, c]) for c in cols]
            gold_ids = [int(tg[b, c]) for c in cols]
            ptxt = tok.decode(pred_ids).replace("<|endoftext|>", "")
            gtxt = tok.decode(gold_ids).replace("<|endoftext|>", "")
            n = max(len(ptxt), len(gtxt))
            ptxt = ptxt.ljust(n) if isinstance(ptxt, str) else ptxt
            hits_chr += [a == b for a, b in zip(ptxt.ljust(n), gtxt.ljust(n))]
    return {"token_acc": round(float(np.mean(hits_tok)), 4),
            "char_acc": round(float(np.mean(hits_chr)), 4), "n": len(hits_tok)}


@torch.no_grad()
def greedy_eval(model, tok, data_dir, device="cpu", max_new=40):
    """逐样本贪心(bs=1:右 PAD 批会让生成 token 的 RoPE 位置错位)。"""
    model.eval()
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    ood = [r for r in recs if r["split_role"] == "ood_comp"]
    res = {}
    eos = tok.eos_token_id
    for r in ood:
        ids = tok(r["views"]["nl"] + ANS_MARK)["input_ids"]
        for _ in range(max_new):
            out = model(input_ids=torch.tensor([ids], device=device))
            nxt = int(out.logits[0, -1].argmax())
            if nxt == eos:
                break
            ids = ids + [nxt]
        gen = tok.decode(ids).split(ANS_MARK)[-1].split("<|endoftext|>")[0]
        ok = cpu_pilot.verify_answer(
            r, cpu_pilot.parse_answer(r["family"], gen))
        f = res.setdefault(r["family"], {"n": 0, "ok": 0})
        f["n"] += 1
        f["ok"] += int(ok)
    model.train()
    return {fam: {"n": f["n"], "success": round(f["ok"] / f["n"], 3)}
            for fam, f in sorted(res.items())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default="out/o1_gate2.json")
    ap.add_argument("--curriculum", action="store_true",
                    help="D1 课程(prim 行混入,0.7/0.4/0.0 三段)——修正 prim 探针的 EOS 协议伪影")
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    print("[load] fp32 CPU ...", flush=True)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.float32)
    m.train()
    n_lora = inject_lora(m)
    params = [p for p in m.parameters() if p.requires_grad]
    n_par = sum(p.numel() for p in params)
    print(f"[lora] 注入 {n_lora} 模块,可训练 {n_par/1e6:.2f}M", flush=True)

    # 基线:未训练 LoRA 的 prim TF(应≈乱猜水平)
    base_probe = prim_tf_probe(m, tok, args.data, seed=20261113)
    print(f"[prim@base] {base_probe}", flush=True)

    rng = np.random.default_rng(20261113)
    train_rows_full = build_rows(args.data, tok, "train")  # 每样本 1 视角基准行
    steps_total = args.epochs * math.ceil(len(train_rows_full) / args.bs)
    opt = torch.optim.AdamW(params, lr=args.lr)
    warmup = 20
    step, t0, log = 0, time.time(), []
    for ep in range(args.epochs):
        # D1 课程(v3 预注册配方):前 1/3 期 70% primitive、中 1/3 40%、末 1/3 0。
        # 作用:让 prim 探针的"短答案+EOS"回到分布内(v2 判负含 EOS 协议伪影)
        p_prim = curr.prim_prob(ep, args.epochs) if args.curriculum else 0.0
        base_rows = build_rows(args.data, tok, "train", views=None,
                               seed=1000 + ep)
        prng = np.random.default_rng(2000 + ep)
        rows = []
        for (seq, n_ans, v, rec) in base_rows:
            if prng.random() < p_prim:
                r2 = curr.primitive_rec(rec)
                text = rec["views"][v] + ANS_MARK + cpu_pilot.answer_text(r2)
                ids2 = tok(text)["input_ids"] + [tok.eos_token_id]
                n2 = len(tok(cpu_pilot.answer_text(r2))["input_ids"]) + 1
                rows.append((ids2[-420:], n2, v, rec))
            else:
                rows.append((seq, n_ans, v, rec))
        order = rng.permutation(len(rows))
        for i0 in range(0, len(order), args.bs):
            chunk = [rows[j] for j in order[i0:i0 + args.bs]]
            ids, att, msk = batch_rows(chunk, tok, args.bs)
            lr_now = args.lr * min(1.0, (step + 1) / warmup)
            for gparam in opt.param_groups:
                gparam["lr"] = lr_now
            out = m(input_ids=ids, attention_mask=att)
            lg = out.logits[:, :-1, :]
            ce = nn.functional.cross_entropy(
                lg.reshape(-1, lg.size(-1)), ids[:, 1:].reshape(-1),
                reduction="none").view(ids.size(0), -1)
            loss = (ce * msk).sum() / msk.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            log.append({"step": step, "loss": round(float(loss), 4),
                        "gn": round(float(gn), 3)})
            if step % 10 == 0:
                print(f"[ep{ep+1} step{step}/{steps_total}] "
                      f"loss={float(loss):.4f} gn={float(gn):.2f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        probe = prim_tf_probe(m, tok, args.data, seed=20261113)
        print(f"[prim@ep{ep+1}] {probe}", flush=True)
        # LoRA 权重逐 epoch 落盘(续训免重跑)
        lora_sd = {n: p.detach().clone() for n, p in m.named_parameters()
                   if p.requires_grad}
        torch.save(lora_sd, args.out.replace(".json", f"_lora_ep{ep+1}.pt"))

    final = {"prim": prim_tf_probe(m, tok, args.data, seed=20261113),
             "ood_greedy": greedy_eval(m, tok, args.data)}
    verdict = "通过(≥0.80,进 prereg v3)" if final["prim"]["token_acc"] >= 0.80 \
        else "判负(<0.80,0.8B 档出局,议 4B 豁免)"
    print(f"[判据] prim token_acc={final['prim']['token_acc']} → {verdict}",
          flush=True)
    result = {"epochs": args.epochs, "lr": args.lr, "curriculum": args.curriculum,
              "n_lora": n_lora,
              "n_trainable_M": round(n_par / 1e6, 2),
              "base_probe": base_probe, "train_log_tail": log[-50:],
              "final": final, "verdict": verdict,
              "train_sec": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in ("final", "verdict")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
