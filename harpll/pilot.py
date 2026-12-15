"""CPU 最小 pilot: tiny transformer × {B0,B1,B2,B3,C1} 全链路冒烟。

目的（上游 §4）: 确认 ①损失数值稳定 ②表征不坍塌 ③oracle/eval 管道正确。
⚠️ 结果是管道冒烟 + 弱信号, 不是研究假设的证据（模型/数据都缩了三个数量级）。

条件设计（tiny 版操作化, 0.8B 正式设计属 O6）:
  B0  NTP only
  B1  NTP + JEPA(主视角表征 → 预测 同样本另一视角表征, stop-grad)
  B2  NTP + 单个共享预测头 → 预测 Z1/Z2/Z3 三个 sheet 表征（平面多目标, 同一空间）
  B3  NTP + 每层一个专属预测头 → 预测对应层 sheet 表征（层级组织, 分空间）
  C1  B1 的错配负对照（配对不同样本的视角）

用法:
  python -m harpll.pilot --data out/pilot_v2 --out out/pilot_run --epochs 6
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import registry, t1_path, t2_transfer, t4_program

SPECIALS = ["<pad>", "<bos>", "<ans>", "<eos>", "<nl>", "<json>", "<math>",
            "<code>", "<z1>", "<z2>", "<z3>"]
PAD, BOS, ANS, EOS = 0, 1, 2, 3
UNK = None  # 构建后指向 <unk>
VIEW_TAG = {"nl": "<nl>", "json": "<json>", "math": "<math>", "code": "<code>"}
Z_TAG = {"Z1": "<z1>", "Z2": "<z2>", "Z3": "<z3>"}


# ---------- 数据 → 文本 ----------

def answer_text(rec: dict) -> str:
    fam, a = rec["family"], rec["answer"]
    if a.get("unreachable"):
        return "IMPOSSIBLE"
    if fam == "T1":
        return ",".join(a["actions"])
    if fam == "T2":
        return ";".join(f"{i}>{j}:{amt}" for i, j, amt in a["ops"])
    if fam == "T4":
        return str(a["value"])
    raise KeyError(fam)


def z_sheet(rec: dict, level: str) -> str:
    return json.dumps(rec["z_labels"][level], ensure_ascii=False, sort_keys=True)


class CharTok:
    def __init__(self, itos: list):
        self.itos = itos
        self.stoi = {c: i for i, c in enumerate(itos)}
        self.unk = self.stoi["<unk>"]

    @staticmethod
    def build(records: list) -> "CharTok":
        chars: set = set()
        for r in records:
            for v in r["views"].values():
                chars |= set(v)
            chars |= set(answer_text(r))
            for lv in ("Z1", "Z2", "Z3"):
                chars |= set(z_sheet(r, lv))
        return CharTok(SPECIALS + sorted(chars) + ["<unk>"])

    def encode(self, s: str) -> list:
        return [self.stoi.get(c, self.unk) for c in s]

    def decode(self, ids) -> str:
        inv = {i: c for c, i in self.stoi.items()}
        return "".join(inv.get(int(i), "") for i in ids)


def build_seq(tok: CharTok, rec: dict, view: str, with_answer: bool,
              max_len: int = 512):
    """返回 (ids, ans_pos, tgt_len)。ans_pos = <ans> token 下标（prompt 末位）。"""
    text = VIEW_TAG[view] + rec["views"][view] + "<ans>"
    ids = [BOS] + tok.encode(text)
    ans_pos = min(len(ids) - 1, max_len - 1)
    tgt = []
    if with_answer:
        tgt = tok.encode(answer_text(rec)) + [EOS]
    return (ids + tgt)[:max_len], ans_pos, len(tgt)


def build_sheet_seq(tok: CharTok, rec: dict, level: str, max_len: int = 512):
    ids = [BOS] + tok.encode(Z_TAG[level] + z_sheet(rec, level))
    return ids[:max_len]


# ---------- tiny transformer ----------

class Block(nn.Module):
    def __init__(self, d: int, nhead: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 3 * d)
        self.fc2 = nn.Linear(3 * d, d)
        self.nhead = nhead
        self.hd = d // nhead

    def forward(self, x, causal):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.nhead, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        att = att.masked_fill(causal, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(y)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class TinyLM(nn.Module):
    def __init__(self, vocab: int, d=128, nlayer=2, nhead=4, ctx=384):
        super().__init__()
        self.ctx = ctx
        self.tok_emb = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, nhead) for _ in range(nlayer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer(
            "causal", torch.triu(torch.ones(ctx, ctx, dtype=torch.bool), 1))

    def forward(self, ids):
        T = ids.size(1)
        assert T <= self.ctx, f"序列超 ctx: {T}"
        x = self.tok_emb(ids) + self.pos_emb.weight[:T]
        causal = self.causal[:T, :T]
        for b in self.blocks:
            x = b(x, causal)
        return self.head(self.ln_f(x)), self.ln_f(x)


def pad_batch(seqs, device):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    return ids.to(device)


def ntp_loss(logits, ids, ans_pos, tgt_lens):
    lg = logits[:, :-1, :]
    tg = ids[:, 1:]
    ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1),
                         reduction="none").view(ids.size(0), -1)
    mask = torch.zeros_like(ce)
    for b, (ap, tl) in enumerate(zip(ans_pos, tgt_lens)):
        if tl > 0:
            mask[b, ap:ap + tl] = 1.0
    return (ce * mask).sum() / mask.sum().clamp(min=1)


def repr_at(hid, pos):
    return hid[torch.arange(hid.size(0)), torch.tensor(pos, device=hid.device)]


def repr_at_last(hid, lens):
    return hid[torch.arange(hid.size(0)),
               torch.tensor([l - 1 for l in lens], device=hid.device)]


def norm_mse(a, b):
    return F.mse_loss(F.normalize(a, dim=-1), F.normalize(b, dim=-1))


def collapse_stats(hi: torch.Tensor) -> dict:
    with torch.no_grad():
        h = F.normalize(hi, dim=-1)
        cos = (h @ h.T)
        off = cos[~torch.eye(cos.size(0), dtype=torch.bool, device=cos.device)]
        return {"repr_std": round(hi.std(dim=0).mean().item(), 4),
                "pair_cos": round(off.mean().item(), 4)}


# ---------- 答案解析与 oracle 判定 ----------

def parse_answer(fam: str, text: str):
    text = text.split("<eos>")[0].strip()
    if fam == "T1":
        if "IMPOSSIBLE" in text:
            return "IMPOSSIBLE"
        return [a for a in text.split(",") if a.strip() in ("U", "D", "L", "R")]
    if fam == "T2":
        if "IMPOSSIBLE" in text:
            return "IMPOSSIBLE"
        return [[int(a), int(b), int(c)]
                for a, b, c in re.findall(r"(\d+)>(\d+):(\d+)", text)]
    if fam == "T4":
        m = re.search(r"-?\d+", text)
        return int(m.group()) if m else None
    raise KeyError(fam)


def verify_answer(rec: dict, cand) -> bool:
    fam = rec["family"]
    if fam == "T1":
        if cand == "IMPOSSIBLE":
            return bool(rec["answer"].get("unreachable"))
        if not isinstance(cand, list):
            return False
        v = t1_path.verify(rec["params"], cand)
        return bool(v["ok"] and v.get("optimal"))
    if fam == "T2":
        if cand == "IMPOSSIBLE":
            return bool(rec["answer"].get("unreachable"))
        if not isinstance(cand, list):
            return False
        return bool(t2_transfer.verify(rec["params"], cand)["ok"])
    if fam == "T4":
        return isinstance(cand, int) and bool(t4_program.verify(rec["params"], cand)["ok"])
    raise KeyError(fam)


# ---------- 训练一个条件 ----------

def train_cond(cond: str, train_recs: list, tok: CharTok, cfg, device):
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    model = TinyLM(len(tok.itos), d=cfg.d, nlayer=cfg.layers, nhead=4,
                   ctx=cfg.ctx).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    n_pred = 3 if cond == "B3" else 1
    preds = [nn.Sequential(nn.Linear(cfg.d, cfg.d), nn.GELU(),
                           nn.Linear(cfg.d, cfg.d)).to(device)
             for _ in range(n_pred)]
    opt = torch.optim.AdamW(
        list(model.parameters()) + [p for pr in preds for p in pr.parameters()],
        lr=cfg.lr, weight_decay=0.01)

    lam = cfg.lam
    log, last_collapse = [], {}
    t0 = time.time()
    for ep in range(cfg.epochs):
        recs = train_recs[:]
        rng.shuffle(recs)
        for i in range(0, len(recs), cfg.batch):
            batch = recs[i:i + cfg.batch]
            views = [rng.choice(["nl", "json", "math", "code"]) for _ in batch]
            built = [build_seq(tok, r, v, True, cfg.ctx) for r, v in zip(batch, views)]
            ids = pad_batch([b[0] for b in built], device)
            ans_pos = [b[1] for b in built]
            tgt_lens = [b[2] for b in built]
            logits, hid = model(ids)
            loss = ntp_loss(logits, ids, ans_pos, tgt_lens)
            jepa_val = 0.0

            if cond in ("B1", "C1"):
                # B1: 同样本另一视角; C1: 错配(同族不同样本)视角
                if cond == "B1":
                    pair_recs = [(r, rng.choice([v2 for v2 in
                                  ("nl", "json", "math", "code") if v2 != v]))
                                 for r, v in zip(batch, views)]
                else:
                    pair_recs = [(rng.choice([x for x in train_recs
                                              if x["family"] == r["family"]
                                              and x["sample_id"] != r["sample_id"]] or [r]),
                                  rng.choice(["nl", "json", "math", "code"]))
                                 for r in batch]
                pb = [build_seq(tok, r, v, False, cfg.ctx) for r, v in pair_recs]
                pids = pad_batch([b[0] for b in pb], device)
                with torch.no_grad():
                    _, hid_j = model(pids)
                hj = repr_at(hid_j, [b[1] for b in pb])
                hi = repr_at(hid, ans_pos)
                jloss = norm_mse(preds[0](hi), hj)
                loss = loss + lam * jloss
                jepa_val = jloss.item()
                last_collapse = collapse_stats(hi)

            elif cond in ("B2", "B3"):
                hi = repr_at(hid, ans_pos)
                sheet_seqs, sheet_map = [], []
                for b_idx, r in enumerate(batch):
                    for lv in ("Z1", "Z2", "Z3"):
                        sheet_seqs.append(build_sheet_seq(tok, r, lv, cfg.ctx))
                        sheet_map.append((b_idx, lv))
                slens = [len(s) for s in sheet_seqs]
                sids = pad_batch(sheet_seqs, device)
                with torch.no_grad():
                    _, shid = model(sids)
                srepr = repr_at_last(shid, slens)
                total = 0.0
                for k, lv in enumerate(("Z1", "Z2", "Z3")):
                    rows = torch.tensor([b for b, l in sheet_map if l == lv],
                                        device=device)
                    tgt = srepr[[i for i, (b, l) in enumerate(sheet_map) if l == lv]]
                    pr = preds[0 if cond == "B2" else k](hi[rows])
                    total = total + norm_mse(pr, tgt)
                jloss = total / 3
                loss = loss + lam * jloss
                jepa_val = jloss.item()
                last_collapse = collapse_stats(hi)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(model.parameters()) + [p for pr in preds for p in pr.parameters()],
                1.0)
            opt.step()
            if (i // cfg.batch) < 200 and cond == "B0":
                print(f"    [cpu-trend] step{i // cfg.batch} loss={loss.item():.6f}")
            log.append({"epoch": ep, "loss": round(loss.item(), 4),
                        "jepa": round(jepa_val, 4) if jepa_val else None})

    ckpt = os.path.join(cfg.out, f"{cond}.pt")
    torch.save({"model": model.state_dict(),
                "preds": [p.state_dict() for p in preds],
                "cfg": vars(cfg), "tok_itos": tok.itos}, ckpt)
    print(f"[{cond}] 训练完成 {time.time()-t0:.0f}s | "
          f"末 10 步 loss {np.mean([x['loss'] for x in log[-10:]]):.3f}")
    return {"log_tail": log[-50:], "collapse": last_collapse, "ckpt": ckpt}


# ---------- 评测 ----------

@torch.no_grad()
def eval_cond(cond: str, ckpt_path: str, eval_splits: dict, tok: CharTok,
              cfg, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = TinyLM(len(tok.itos), d=cfg.d, nlayer=cfg.layers, nhead=4,
                   ctx=cfg.ctx).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    out = {}
    feats = {}  # 探针特征
    for split, recs in eval_splits.items():
        per_fam = {}
        n_ok = n_fmt = 0
        H = []
        for r in recs:
            built = build_seq(tok, r, "nl", with_answer=False, max_len=cfg.ctx - 40)
            ids_list = built[0]
            ids = torch.tensor([ids_list], device=device)
            repr_pos = min(built[1], len(ids_list) - 1)
            gen = list(ids_list)
            for _ in range(40):
                logits, _ = model(torch.tensor([gen[-cfg.ctx:]], device=device))
                nxt = int(logits[0, -1].argmax())
                gen.append(nxt)
                if nxt == EOS:
                    break
            text = tok.decode(gen[built[1] + 1:])
            cand = parse_answer(r["family"], text)
            ok = verify_answer(r, cand)
            pf = per_fam.setdefault(r["family"], {"n": 0, "ok": 0, "fmt_err": 0})
            pf["n"] += 1
            pf["ok"] += int(ok)
            if not ok and cand not in ("IMPOSSIBLE", None) and not isinstance(cand, int):
                if cand == [] or all(x is None for x in cand):
                    n_fmt += 1
                    pf["fmt_err"] += 1
            n_ok += int(ok)
            _, hid = model(ids)
            H.append(hid[0, repr_pos].cpu().numpy())
        out[split] = {"n": len(recs), "success": round(n_ok / max(len(recs), 1), 3),
                      "fmt_err": n_fmt,
                      "per_family": {k: {"success": round(v["ok"] / v["n"], 3),
                                         "n": v["n"]}
                                     for k, v in per_fam.items()}}
        feats[split] = np.array(H)
    return out, feats


# ---------- 探针（H3 冒烟版: Z2 约束标志二分类, 冻结表征 + 岭回归） ----------

def z2_label(rec: dict) -> int:
    fam = rec["family"]
    if fam == "T1":
        return int("gate_locked_until_switch" in rec["z_labels"]["Z2"])
    if fam == "T2":
        return int(len(rec["z_labels"]["Z2"].get("rules", [])) > 0)
    return int(len(rec["z_labels"]["Z2"].get("conds", [])) > 0)


def probe(feats, recs_by_split, seed=0):
    rng = np.random.default_rng(seed)
    report = {}
    for fam in ("T1", "T2", "T4"):
        Xtr, ytr = [], []
        for split, recs in recs_by_split.items():
            if split not in ("iid_test", "iid_val"):
                continue
            for r, h in zip(recs, feats[split]):
                if r["family"] == fam:
                    Xtr.append(h)
                    ytr.append(z2_label(r))
        if len(set(ytr)) < 2 or len(ytr) < 8:
            report[fam] = {"skip": "标签单一或样本不足"}
            continue
        Xtr = np.array(Xtr)
        Xtr = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-8)
        lam = 1.0
        w = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]),
                            Xtr.T @ np.array(ytr, dtype=float))
        Xte, yte = [], []
        for r, h in zip(recs_by_split.get("ood_comp", []), feats.get("ood_comp", [])):
            if r["family"] == fam:
                Xte.append(h)
                yte.append(z2_label(r))
        if not yte:
            report[fam] = {"skip": "ood_comp 无该族样本"}
            continue
        Xte = np.array(Xte)
        Xte = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-8)
        acc = float((((Xte @ w) > 0.5) == np.array(yte)).mean())
        shuf = float((((Xte @ w) > 0.5) ==
                      rng.permutation(np.array(yte))).mean())
        report[fam] = {"acc": round(acc, 3), "shuffled": round(shuf, 3),
                       "n_train": len(ytr), "n_test": len(yte)}
    return report


# ---------- 主流程 ----------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--out", default="out/pilot_run")
    ap.add_argument("--conds", default="B0,B1,B2,B3,C1")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--seed", type=int, default=20261113)
    cfg = ap.parse_args(argv)
    cfg.out = cfg.out
    os.makedirs(cfg.out, exist_ok=True)
    device = "cpu"
    torch.set_num_threads(os.cpu_count() or 8)

    recs = [json.loads(l) for l in
            open(os.path.join(cfg.data, "samples.jsonl"), encoding="utf-8")]
    train_recs = [r for r in recs if r["split_role"] == "train"]
    eval_splits = {}
    for sp in ("iid_val", "iid_test", "ood_comp", "ood_len", "ood_style",
               "ood_domain", "counterfactual"):
        pool = [r for r in recs if r["split_role"] == sp]
        if pool:
            eval_splits[sp] = pool
    # 学习健全性检查: 按族分层的训练集抽样（成功率高=NTP 学到了格式与任务）
    fam_train: dict = {}
    for r in train_recs:
        fam_train.setdefault(r["family"], []).append(r)
    eval_splits["train_sample"] = [r for fam in ("T1", "T2", "T4")
                                   for r in fam_train[fam][:10]]
    tok = CharTok.build(recs)
    print(f"数据: train {len(train_recs)} / eval "
          f"{ {k: len(v) for k, v in eval_splits.items()} } | 词表 {len(tok.itos)}")

    report = {"cfg": vars(cfg), "conds": {}}
    feats_last = None
    for cond in cfg.conds.split(","):
        info = train_cond(cond, train_recs, tok, cfg, device)
        ev, feats = eval_cond(cond, info["ckpt"], eval_splits, tok, cfg, device)
        info["eval"] = ev
        info["probe"] = probe(feats, eval_splits, seed=cfg.seed)
        report["conds"][cond] = info
        feats_last = feats
        print(f"[{cond}] eval:", json.dumps(ev, ensure_ascii=False))
        print(f"[{cond}] probe:", json.dumps(info["probe"], ensure_ascii=False))
        print(f"[{cond}] collapse:", json.dumps(info["collapse"], ensure_ascii=False))

    with open(os.path.join(cfg.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("report →", os.path.join(cfg.out, "report.json"))


if __name__ == "__main__":
    main()
