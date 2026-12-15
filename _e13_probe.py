# -*- coding: utf-8 -*-
"""E13-lite:同一批隐状态上比较两种读出(决定要不要重训 LoRA)。

问题(Q1/Q3):深带的瓶颈是"表示里没有 D"还是"读出没做 argmin"?
做法:
  1) 用 M50r 权重(无表)对每个金标状态取最后一层隐状态 h(批量前向);
  2) 在**同一批 h** 上训四种头,只训头、不动 LoRA:
       cls-lin   4 类 softmax(等价于现有动作读出,但是线性)
       reg-lin   h → 四邻 Δ = D(落点) − D(当前),取 argmin(线性)
       cls-mlp / reg-mlp   同上的两层 MLP(检验"线性可解码"这条 Q1 判据)
  3) 在三个评测带上算 q_f(唯一保距动作口径,与 E11 同)与遮罩命中率。

判据(冻结):
  - 若 reg-* 的深带 q_f ≥ 87%(≈ 现模型 85.3% + 检出线 2.3pp),且 reg-lin 与 reg-mlp 接近
    ⇒ 信息**线性可解码**,瓶颈在读出/损失 ⇒ 值得做 E13 全量微调;
  - 若 reg-* < 85%,而 cls-* ≈ 85% ⇒ 头换不动,瓶颈在表示 ⇒ 转结构(Q6)/谱基,不烧训练。

用法(VPS):
  python _e13_probe.py --root out_m50r/R --train-data data/mix_M50 --device cuda
输出: out_calib/e13_probe.json + 控制台表。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")

import torch

from harpll.t1_value import T1Env, load_model, load_tok, state_text

ACT = ("U", "D", "L", "R")
DM = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
BANDS = (("in", "data/pilot_v8", "ood_len"),
         ("mid", "data/ood_len2", "ood_len2"),
         ("deep", "data/ood_len3", "ood_len3"))


def bfs_dist(env):
    """到**终点**的距离(修正 2026-12-14:此前从起点正向 BFS,标签动作的 Δ 恒为 +1,方向写反)。
    env.bfs() 只能从给定状态算,这里用 D[s] = env.bfs(s) 逐状态求。"""
    return None  # 不再预计算整张表;见 collect() 里的改法


def build_path(rec):
    env = T1Env(rec["params"])
    acts = rec["answer"]["actions"]
    s = env.init_state()
    path = []
    for a in acts:
        path.append((a, env.step(s, a)))
        s = env.step(s, a)
    return env, path


def collect(model, tok, recs, device, per_problem=0, tag="", max_len=2600, bs=8):
    """返回 h[N,D]、gold[N]、delta[N,4]、mask[N,4]、metas。逐题取金标前缀前向。"""
    hs, gs, ds, ms, metas, ks = [], [], [], [], [], []
    buf, meta = [], []

    def flush():
        if not buf:
            return
        L = max(len(x) for x in buf)
        ids = torch.zeros((len(buf), L), dtype=torch.long)
        att = torch.zeros((len(buf), L), dtype=torch.long)
        for i, x in enumerate(buf):
            ids[i, :len(x)] = torch.tensor(x)
            att[i, :len(x)] = 1
        with torch.no_grad():
            out = model.model(input_ids=ids.to(device),
                              attention_mask=att.to(device)).last_hidden_state
        last = att.sum(1) - 1
        hs.append(out[torch.arange(out.shape[0]), last].float().cpu())
        for k in range(len(buf)):
            gs.append(meta[k][0]); ds.append(meta[k][1]); ms.append(meta[k][2])
            metas.append(meta[k][3]); ks.append(meta[k][4])
        buf.clear(); meta.clear()

    for r in recs:
        env, full = build_path(r)
        acts = r["answer"]["actions"]
        idxs = list(range(len(acts)))
        if per_problem and len(idxs) > per_problem:
            step = max(1, len(idxs) // per_problem)
            idxs = idxs[::step][:per_problem]
        for j in idxs:
            s = full[j - 1][1] if j > 0 else env.init_state()
            text = state_text(r, full[:j]) + f"第{len(full[:j]) + 1}步: "
            ids = tok(text)["input_ids"]
            if len(ids) > max_len:
                continue
            delta = [float("nan")] * 4
            mask = [0] * 4
            keep = [0] * 4
            d_cur = env.bfs(s)
            for i, a in enumerate(ACT):
                if a in env.legal(s):
                    mask[i] = 1
                    d_nxt = env.bfs(env.step(s, a))
                    delta[i] = (10 ** 9 if d_nxt is None else d_nxt) -                                (10 ** 9 if d_cur is None else d_cur)
                    # 判据用:该动作是否落在最短路上(并列最优也算对)
                    keep[i] = int(d_nxt is not None and d_cur is not None and d_nxt == d_cur - 1)
            buf.append(ids); meta.append((ACT.index(acts[j]), delta, mask, (r["sample_id"], j), keep))
            if len(buf) >= bs:
                flush()
    flush()
    if not hs:
        return None
    return (torch.cat(hs), torch.tensor(gs), torch.tensor(ds), torch.tensor(ms), metas,
            torch.tensor(ks))


def run_heads(Htr, evals, steps, device):
    Xtr0 = Htr[0].to(device); gtr = Htr[1].to(device)
    dtr = Htr[2].to(device); mtr = Htr[3].to(device)
    # Δ 的真实范围:最优动作 -1;其余 >= +1(绕一步)。直接回归原值。
    tgt_full = torch.nan_to_num(dtr, nan=0.0).clamp(min=-2.0, max=12.0)
    mu, sd = Xtr0.mean(0, keepdim=True), Xtr0.std(0, keepdim=True).clamp(min=1e-4)
    Xtr = (Xtr0 - mu) / sd

    def make(kind):
        d = Xtr.shape[1]
        if kind.endswith("mlp"):
            return torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.GELU(),
                                       torch.nn.Linear(256, 4)).to(device)
        return torch.nn.Linear(d, 4).to(device)

    def train_head(kind, objective):
        torch.manual_seed(0)
        net = make(kind)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for st in range(steps):
            sc = net(Xtr)
            if objective == "cls":
                sc = sc.masked_fill(mtr == 0, -1e9)
                loss = torch.nn.functional.cross_entropy(sc, gtr)
            else:
                pred = (sc * mtr).clamp(min=-2.0, max=12.0)
                loss = ((pred - tgt_full) ** 2 * mtr).sum() / mtr.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
        return net

    heads = {}
    for kind in ("lin", "mlp"):
        heads[(kind, "cls")] = train_head(kind, "cls")
        heads[(kind, "reg")] = train_head(kind, "reg")
    report = {}
    for kind in ("lin", "mlp"):
        for obj in ("cls", "reg"):
            net = heads[(kind, obj)]
            row = {}
            for name in ("in", "mid", "deep"):
                X, g, d, mk, metas, keep = evals[name]
                Xn = (X.to(device) - mu) / sd
                mkd = mk.to(device)
                with torch.no_grad():
                    sc = net(Xn)
                if obj == "cls":
                    pred = sc.masked_fill(mkd == 0, -1e9).argmax(1).cpu()
                else:
                    pred = sc.masked_fill(mkd == 0, 1e9).argmin(1).cpu()
                # 统一判据:选中的动作落在最短路上(与自由运行同口径;并列状态不再靠运气)
                on_short = keep.gather(1, pred.unsqueeze(1)).squeeze(1)
                hit = int(on_short.sum())
                row[name] = {"hit": hit, "n": int(g.numel()),
                             "acc": round(hit / max(g.numel(), 1), 4)}
            report[f"{kind}-{obj}"] = row
            print(f"[e13] {kind}-{obj}: " + "  ".join(
                f"{k} {v['hit']}/{v['n']}={v['acc']:.3f}" for k, v in row.items()), flush=True)
    return report, heads, mu, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out_m50r/R")
    ap.add_argument("--train-data", default="data/mix_M50")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--per-problem", type=int, default=6)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--out", default="out_calib/e13_probe.json")
    ap.add_argument("--selftest", action="store_true", help="用随机 h 走一遍头训练/评测(零 GPU 形状检查)")
    args = ap.parse_args()

    if args.selftest:
        torch.manual_seed(0)
        D = 64
        def fake(n):
            h = torch.randn(n, D)
            g = torch.randint(0, 4, (n,))
            d = torch.full((n, 4), float("nan")); m = torch.zeros(n, 4)
            for i in range(n):
                k = int(torch.randint(2, 5, (1,)))
                d[i, :k] = torch.randint(-1, 3, (k,)).float(); m[i, :k] = 1
            # 让标签与 h 的前 4 维线性相关(可学)
            h[:, :4] = -d.nan_to_num(0.0)[:, :4]
            # 让 gold = 掩码内 Δ 最小者 ⇒ 两种头都应当学得会(端到端可学性检查)
            dd = d.clone(); dd[m == 0] = 1e9
            g = dd.argmin(1)
            # keep:落在最短路上(Δ == 最小值)的合法动作
            mn = dd.min(1, keepdim=True).values
            keep = ((dd == mn) & (m == 1)).int()
            return (h, g, d, m, [("x", 0)] * n, keep)
        Htr = fake(2000)
        evals = {k: fake(300) for k in ("in", "mid", "deep")}
        r, _h, _m, _s = run_heads(Htr, evals, 60, "cpu")
        print("[e13] selftest OK, heads:", list(r))
        return

    tok = load_tok()
    m = load_model(args.root, args.seed, args.cond, args.device)
    m.eval()

    t0 = time.time()
    tr = [json.loads(l) for l in open(os.path.join(args.train_data, "samples.jsonl"),
                                     encoding="utf-8")]
    tr = [r for r in tr if r.get("split_role") == "train" and r.get("family") == "T1"]
    print(f"[e13] 训练题 {len(tr)}", flush=True)
    Htr = collect(m, tok, tr, args.device, per_problem=args.per_problem, tag="train")
    print(f"[e13] 训练状态 {Htr[0].shape[0]} ({time.time()-t0:.0f}s)", flush=True)

    evals = {}
    for name, ddir, split in BANDS:
        recs = [json.loads(l) for l in open(os.path.join(ddir, "samples.jsonl"), encoding="utf-8")]
        pool = [r for r in recs if r.get("split_role") == split and r.get("family") == "T1"]
        evals[name] = collect(m, tok, pool, args.device, per_problem=0)
        print(f"[e13] eval {name} n={evals[name][0].shape[0]} ({time.time()-t0:.0f}s)", flush=True)

    report, heads, mu, sd = run_heads(Htr, evals, args.steps, args.device)

    _out = os.path.dirname(args.out) or "out_calib"
    torch.save({"state_dict": heads[("lin", "cls")].state_dict(),
                "mu": mu.cpu(), "std": sd.cpu(), "dim": int(mu.numel()), "mode": "cls"},
               os.path.join(_out, "e13fix_head_cls.pt"))
    # lin-reg 预测的是 ΔD(越小越好);rollout 侧须用 -sc 取 argmax
    torch.save({"state_dict": heads[("lin", "reg")].state_dict(),
                "mu": mu.cpu(), "std": sd.cpu(), "dim": int(mu.numel()), "mode": "reg"},
               os.path.join(_out, "e13fix_head_reg.pt"))
    print(f"[e13] 已保存 heads -> {_out}/e13fix_head_cls.pt, e13fix_head_reg.pt", flush=True)
    json.dump({"args": vars(args), "train_states": int(Htr[0].shape[0]),
               "report": report, "sec": round(time.time() - t0)},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[e13] DONE -> {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
