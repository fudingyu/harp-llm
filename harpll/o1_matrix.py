# -*- coding: utf-8 -*-
"""O1 主检验矩阵(PREG-v3):B0/B1/B2/B3/C1/C2 @ Qwen3.5-0.8B LoRA-SFT。

与 run_matrix.py 的差别:训练栈 = torch CPU autograd(v3 的手工 layer_seeds
手术在 autograd 下不需要);推理参数量前提 = LoRA 合并回权重+辅助头丢弃。

 JEPA 公共件:repr = 末层 hidden @ prompt 末位;目标 no-grad 前向;stop-grad +
norm-MSE;λ=0.5(v1 冻结);头 = 2 层 MLP,训练后丢弃。
eval.json 布局与 matrix_v1 相同(seed*/cond*/eval.json)→ aggregate.py 直接复用。

用法:
  python -m harpll.o1_matrix --seeds 20261113 --conditions B0,B1,B2,B3,C1,C2
  python -m harpll.o1_matrix --conditions B3 --smoke-steps 15   # 冒烟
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
import torch.nn.functional as F

from . import pilot as cpu_pilot
from .vk_pilot import VIEWS
from .vk_eval import probe_three_levels
from .o1_gate2 import (LoraLine, inject_lora, build_rows, ANS_MARK, HF_DIR)

PAD = None  # 运行时取 tok.eos_token_id


class NPredT(nn.Module):
    """torch 版预测头(d→d→d, GELU);命名避开 LoRA 目标后缀。"""

    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        nn.init.normal_(self.fc1.weight, 0, 0.02)
        nn.init.normal_(self.fc2.weight, 0, 0.02)

    def forward(self, h):
        return self.fc2(F.gelu(self.fc1(h)))


def norm_mse(a, b):
    """stop-grad + norm-MSE(目标端 detach,与 v1 jepa_loss_grad 语义一致)。"""
    return F.mse_loss(F.normalize(a, dim=-1), F.normalize(b.detach(), dim=-1))


def batch_o1(rows, tok, device="cpu"):
    T = max(len(r[0]) for r in rows)
    pad = tok.eos_token_id
    ids = torch.full((len(rows), T), pad, dtype=torch.long)
    att = torch.zeros(len(rows), T, dtype=torch.long)
    msk = torch.zeros(len(rows), T - 1)
    lens, n_ans = [], []
    for i, (seq, na, v, rec) in enumerate(rows):
        L = len(seq)
        ids[i, :L] = torch.tensor(seq)
        att[i, :L] = 1
        msk[i, L - 1 - na:L - 1] = 1.0
        lens.append(L)
        n_ans.append(na)
    return ids, att, msk, lens, n_ans


def prompt_repr(h, lens, n_ans):
    """prompt 末位行的 hidden。[B, d]"""
    pos = torch.tensor([l - na - 1 for l, na in zip(lens, n_ans)])
    return h[torch.arange(h.size(0)), pos]


def last_repr(h, lens):
    """末个非 PAD 行的 hidden(sheet/pair 目标用)。[B, d]"""
    pos = torch.tensor([l - 1 for l in lens])
    return h[torch.arange(h.size(0)), pos]


def pair_rows(rows, cond, tok, seed=0):
    """B1=同样本异视角 / C1=同族异样本(配方同 run_matrix:(i+N//7)%N)。"""
    prng = np.random.default_rng(seed)
    out = []
    if cond == "B1":
        for seq, na, v, rec in rows:
            v2 = prng.choice([x for x in VIEWS if x != v])
            ids = tok(rec["views"][v2] + ANS_MARK)["input_ids"]
            out.append((ids[-420:], 0, v2, rec))
        return out
    # C1
    fam_map = {}
    for _, _, _, rec in rows:
        fam_map.setdefault(rec["family"], []).append(rec)
    for seq, na, v, rec in rows:
        lst = fam_map[rec["family"]]
        N = len(lst)
        mate = lst[(lst.index(rec) + max(N // 7, 1)) % N]
        ids = tok(mate["views"][v] + ANS_MARK)["input_ids"]
        out.append((ids[-420:], 0, v, mate))
    return out


def sheet_rows(recs, lv, tok):
    out = []
    for rec in recs:
        text = cpu_pilot.Z_TAG[lv] + cpu_pilot.z_sheet(rec, lv)
        ids = tok(text)["input_ids"]
        out.append((ids[-420:], 0, None, rec))
    return out


@torch.no_grad()
def target_repr(model, rows, tok, bs=8, device="cpu"):
    """no-grad 前向取目标 repr([B, d])。"""
    outs = []
    for i0 in range(0, len(rows), bs):
        chunk = rows[i0:i0 + bs]
        ids, att, _, lens, _ = batch_o1(chunk, tok)
        h = model.model(input_ids=ids.to(device),
                        attention_mask=att.to(device)).last_hidden_state
        outs.append(last_repr(h, lens))
    return torch.cat(outs, 0)


def train_cond(cond, seed, data_dir, tok, cfg, device="cpu"):
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.float32)
    if getattr(cfg, "fp16", False) and device == "cuda":
        m = m.half()
    m.to(device)
    m.train()
    inject_lora(m)
    heads_d = d = m.config.get_text_config().hidden_size
    heads = ([NPredT(d)] if cond in ("B1", "C1", "B2") else
             [NPredT(d) for _ in range(3)] if cond == "B3" else [])
    for h in heads:
        h.to(device)
    params = [p for p in m.parameters() if p.requires_grad] + \
             [p for h in heads for p in h.parameters()]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    head_w = getattr(m, "lm_head", None)
    if head_w is None:
        head_w = m.model.embed_tokens  # tied embedding 作输出头(tied 架构)
    epochs = math.ceil(cfg.epochs * 1.74) if cond == "C2" else cfg.epochs

    def dev(t):
        return t.to(device)

    rng = np.random.default_rng(seed)
    warmup, log = 20, []
    step, t0 = 0, time.time()
    n_tok_acc = 0
    for ep in range(epochs):
        rows = build_rows(data_dir, tok, "train", views=None, seed=1000 + ep)
        order = rng.permutation(len(rows))
        for i0 in range(0, len(order), cfg.bs):
            chunk = [rows[j] for j in order[i0:i0 + cfg.bs]]
            ids, att, msk, lens, n_ans = batch_o1(chunk, tok)
            ids, att, msk = dev(ids), dev(att), dev(msk)
            n_tok_acc += int(att.sum())
            h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            logits = head_w(h[:, :-1])
            ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                 ids[:, 1:].reshape(-1),
                                 reduction="none").view(ids.size(0), -1)
            loss = (ce * msk).sum() / msk.sum().clamp(min=1)
            jloss = 0.0
            if cond in ("B1", "C1", "B2", "B3"):
                repr_i = prompt_repr(h, lens, n_ans)
                if cond in ("B1", "C1"):
                    repr_j = target_repr(m, pair_rows(chunk, cond, tok), tok,
                                         device=device)
                    jloss = norm_mse(heads[0](repr_i), repr_j)
                else:
                    recs = [c[3] for c in chunk]
                    tgts = [target_repr(m, sheet_rows(recs, lv, tok), tok,
                                        device=device)
                            for lv in ("Z1", "Z2", "Z3")]
                    if cond == "B3":
                        jloss = sum(norm_mse(hd(repr_i), tg)
                                    for hd, tg in zip(heads, tgts)) / 3
                    else:
                        jloss = sum(norm_mse(heads[0](repr_i), tg)
                                    for tg in tgts) / 3
                loss = loss + cfg.lam * jloss
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr_now = cfg.lr * min(1.0, (step + 1) / warmup)
            for gparam in opt.param_groups:
                gparam["lr"] = lr_now
            opt.step()
            step += 1
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"NaN@{cond}@seed{seed}@step{step}")
            log.append({"step": step, "loss": round(float(loss), 4),
                        "ce": round(float(ce.mean()), 4),
                        "jepa": round(float(jloss), 4) if jloss else 0.0})
            if cfg.smoke_steps and step >= cfg.smoke_steps:
                return m, heads, log, {"smoke": True, "steps": step}
        print(f"[{cond}@{seed}] ep{ep+1}/{epochs} "
              f"loss={np.mean([x['loss'] for x in log[-30:]]):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if getattr(cfg, "bench_epochs", 0) and ep + 1 >= cfg.bench_epochs:
            dt = time.time() - t0
            info = {"bench": True, "steps": step, "epochs": ep + 1,
                    "tokens": n_tok_acc, "sec": round(dt, 1),
                    "tok_per_s": round(n_tok_acc / max(dt, 1e-9), 2),
                    "s_per_step": round(dt / max(step, 1), 3)}
            print(f"[bench] {cond}@{seed} {info}", flush=True)
            return m, heads, log, info
    print(f"[{cond}@{seed}] 训练完成 ({time.time()-t0:.0f}s)", flush=True)
    return m, heads, log, {"steps": step, "epochs": epochs}


# ---------------------------------------------------------------- 评测

@torch.no_grad()
def gen_eval(model, tok, recs, max_new=40, device="cpu"):
    """贪心生成 bs=1(位置无错位),parse+verify。"""
    model.eval()
    res = {}
    eos = tok.eos_token_id
    for r in recs:
        ids = tok(r["views"]["nl"] + ANS_MARK)["input_ids"]
        tids = torch.tensor([ids], device=device)
        for _ in range(max_new):
            out = model(input_ids=tids)
            nxt = int(out.logits[0, -1].argmax())
            if nxt == eos:
                break
            tids = torch.cat([tids, torch.tensor([[nxt]], device=device)], 1)
        gen = tok.decode(tids[0].tolist()).split(ANS_MARK)[-1].split("<|endoftext|>")[0]
        ok = cpu_pilot.verify_answer(
            r, cpu_pilot.parse_answer(r["family"], gen))
        f = res.setdefault(r["family"], {"n": 0, "ok": 0})
        f["n"] += 1
        f["ok"] += int(ok)
    model.train()
    per = {fam: {"n": f["n"], "ok": f["ok"]}
           for fam, f in sorted(res.items())}
    n_ok = sum(f["ok"] for f in res.values())
    return {"n": sum(f["n"] for f in res.values()),
            "success": round(n_ok / max(sum(f["n"] for f in res.values()), 1), 4),
            "per_family": {k: round(v["ok"] / max(v["n"], 1), 4)
                           for k, v in per.items()}}


@torch.no_grad()
def probe_feats(model, tok, recs, bs=8, device="cpu"):
    """prompt 末位 hidden 作探针特征。"""
    model.eval()
    feats, meta = [], []
    for i0 in range(0, len(recs), bs):
        chunk = recs[i0:i0 + bs]
        rows = []
        for r in chunk:
            ids = tok(r["views"]["nl"] + ANS_MARK)["input_ids"]
            rows.append((ids[-420:], 0, "nl", r))
        ids, att, _, lens, _ = batch_o1(rows, tok)
        h = model.model(input_ids=ids.to(device),
                        attention_mask=att.to(device)).last_hidden_state
        f = last_repr(h, lens).float().cpu().numpy()
        feats += [f[b] for b in range(len(chunk))]
        meta += chunk
    model.train()
    return [{"family": r["family"], "feat": f, "ok": None,
             "template_id": r["template_id"], "sample_id": r["sample_id"]}
            for f, r in zip(feats, meta)]


def eval_cond(model, tok, data_dir, seed=0, device="cpu"):
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    by = {}
    for r in recs:
        by.setdefault(r["split_role"], []).append(r)
    train = by.get("train", [])
    fam_train = {}
    for r in train:
        fam_train.setdefault(r["family"], []).append(r)
    eval_splits = {"train_sample": [r for fam in ("T1", "T2", "T4")
                                    for r in fam_train[fam][:10]]}
    for sp in ("iid_val", "iid_test", "ood_comp", "counterfactual"):
        if by.get(sp):
            eval_splits[sp] = by[sp]
    agg, detail = {}, {}
    for sp, recs_sp in eval_splits.items():
        agg[sp] = gen_eval(model, tok, recs_sp, device=device)
        detail[sp] = probe_feats(model, tok, recs_sp, device=device)
    probe = probe_three_levels(detail, eval_splits)
    return {"eval": agg, "probe": probe}


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--out", default="out/o1_matrix_v1")
    ap.add_argument("--conditions", default="B0,B1,B2,B3,C1,C2")
    ap.add_argument("--seeds", default="20261113,20261114,20261115")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--device", default="cpu", help="cpu|cuda(MX150 测速)")
    ap.add_argument("--fp16", action="store_true",
                    help="cuda 上半精度(仅测速;正式口径仍 fp32)")
    ap.add_argument("--bench-epochs", type=int, default=0,
                    help="跑满 N epoch 后打印 tok/s 并停(测速开关)")
    args = ap.parse_args(argv)
    if args.device == "cuda":
        assert torch.cuda.is_available(), "cuda 不可用"
        print(f"[device] {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB)",
              flush=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    os.makedirs(args.out, exist_ok=True)

    for seed_s in args.seeds.split(","):
        seed = int(seed_s)
        for cond in args.conditions.split(","):
            out_dir = os.path.join(args.out, f"seed{seed}", cond)
            os.makedirs(out_dir, exist_ok=True)
            eval_json = os.path.join(out_dir, "eval.json")
            if os.path.exists(eval_json):
                print(f"[matrix] {cond}@{seed} 已完成,跳过", flush=True)
                continue
            print(f"[matrix] === {cond}@{seed} ===", flush=True)
            m, heads, log, info = train_cond(cond, seed, args.data, tok,
                                             args, device=args.device)
            torch.save(
                {n: p.detach().clone() for n, p in m.named_parameters()
                 if p.requires_grad} |
                {f"head{k}.{n}": p.detach().clone()
                 for k, h in enumerate(heads)
                 for n, p in h.named_parameters()},
                os.path.join(out_dir, f"{cond}_lora.pt"))
            if args.no_eval or info.get("smoke"):
                print(f"[matrix] {cond}@{seed} 训练完成(跳过评测)",
                      flush=True)
                continue
            ev = eval_cond(m, tok, args.data, device=args.device)
            ev["train_log_tail"] = log[-50:]
            ev["ckpt"] = os.path.join(out_dir, f"{cond}_lora.pt")
            with open(eval_json, "w", encoding="utf-8") as f:
                json.dump(ev, f, ensure_ascii=False, indent=2)
            print(f"[matrix] {cond}@{seed} eval 完成 → {eval_json}",
                  flush=True)
            del m
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
