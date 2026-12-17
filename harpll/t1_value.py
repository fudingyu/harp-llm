# -*- coding: utf-8 -*-
"""B 线: T1 选步验证器(状态价值头 + 符号搜索)。

动机(v5 分诊): T1 错步里 44% 撞障碍(非法)、42% 合法但非最优 → 只查合法性
只能救四成;剩余需要"离目标还有多远"的价值信号。

本脚本三个部件(不新增推理参数,价值头 2048→1):
  1) T1Env: 只读题面规则(障碍/门/边界)的符号环境;搜索用它做状态转移,
     不用 BFS 最短距离(那是训练标签/评测 oracle)。
  2) 价值头: 在冻结 F0 checkpoint 的隐状态上回归"剩余最短距离 h(s)";
     训练集 = gold 前缀 + 每步全部合法候选 + 随机游走状态(标签由 oracle BFS 给)。
  3) 搜索: 每步对合法动作枚举候选状态,价值头选 h 最小者;与"合法过滤"
     (模型贪心动作非法时改选最高概率合法动作)对照。

子命令:
  extract  抽隐状态 + 标签(训练/评测 split,需 GPU)
  train    岭回归/MLP + R²/MAE + gold 状态候选排名准确率(CPU)
  filter   合法约束解码基线(需 GPU)
  search   价值头引导搜索(需 GPU)

用法(VPS, F0@2502):
  python -m harpll.t1_value extract --root out_v5 --data data/pilot_v5 \
      --seed 20261113 --splits train,iid_val,ood_comp,ood_len --n-train 400
  python -m harpll.t1_value train --dir out_t1_value
  python -m harpll.t1_value filter --root out_v5 --data data/pilot_v5 \
      --seed 20261113 --splits ood_comp,ood_len --max-new 640
  python -m harpll.t1_value search --root out_v5 --data data/pilot_v5 \
      --seed 20261113 --splits ood_comp,ood_len --dir out_t1_value
"""
from __future__ import annotations

import argparse
import json
import os
import random

ACTIONS = ("U", "D", "L", "R")
DMAP = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


# ---------- 符号环境(只读题面规则;无最短距离) ----------

class T1Env:
    def __init__(self, params):
        self.w, self.h = params["w"], params["h"]
        self.start = tuple(params["start"])
        self.goal = tuple(params["goal"])
        self.obs = {tuple(o) for o in params["obstacles"]}
        self.gate = params["gate"]
        self.gc = tuple(self.gate["gate_cell"]) if self.gate else None
        self.sw = tuple(self.gate["switch"]) if self.gate else None

    def init_state(self):
        r, c = self.start
        return (r, c, bool(self.gate) and (r, c) == self.sw)

    def legal(self, s):
        r, c, hs = s
        out = []
        for a in ACTIONS:
            dr, dc = DMAP[a]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < self.h and 0 <= nc < self.w):
                continue
            if (nr, nc) in self.obs:
                continue
            if self.gate and (nr, nc) == self.gc and not hs:
                continue
            out.append(a)
        return out

    def step(self, s, a):
        r, c, hs = s
        dr, dc = DMAP[a]
        nr, nc = r + dr, c + dc
        nhs = hs or (bool(self.gate) and (nr, nc) == self.sw)
        return (nr, nc, nhs)

    def is_goal(self, s):
        return (s[0], s[1]) == self.goal

    def min_answer_steps(self):
        """最短答案下界(题面规则可算):曼哈顿距离 + 必须先刷卡再进门。
        搜索在达到该长度且到目标时停止,避免超长路径被判非最优。"""
        sr, sc = self.start
        gr, gc = self.goal
        direct = abs(sr - gr) + abs(sc - gc)
        if not self.gate:
            return direct
        via = (abs(sr - self.sw[0]) + abs(sc - self.sw[1])
               + abs(self.sw[0] - self.gc[0]) + abs(self.sw[1] - self.gc[1])
               + abs(self.gc[0] - gr) + abs(self.gc[1] - gc))
        return min(direct, via)

    def bfs(self, s):
        """从任意状态到 goal 的最短距离(训练标签用;搜索不用)。"""
        from collections import deque
        seen = {s: 0}
        q = deque([s])
        while q:
            cur = q.popleft()
            if self.is_goal(cur):
                return seen[cur]
            for a in self.legal(cur):
                ns = self.step(cur, a)
                if ns not in seen:
                    seen[ns] = seen[cur] + 1
                    q.append(ns)
        return None


def gold_path(rec):
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    for a in rec["answer"]["actions"]:
        s = env.step(s, a)
        path.append((a, s))
    return env, path


def state_text(rec, path, summary_every=0, rel=False, chunk=0, view="nl"):
    """rel=True:步骤行改用"还剩 d 步"(d=BFS 距离)代替绝对步号。

    注意:d 来自 BFS,属于 **oracle 辅助输入**,读数必须与"纯模型能力"分线报告。

    chunk>0:每 chunk 步插入一行 `[重规划]`(实验 9)。该行**只写当前位置**,
    不含 BFS 距离/剩余步数,因此不是 oracle 辅助。训练与推理共用本函数 ⇒ 格式一致。"""
    from .o1_cot import STEPS_MARK
    if view and view != "nl":
        if view not in rec["views"]:
            raise KeyError(f"view={view!r} missing in sample {rec.get('sample_id')!r}")
        head = rec["views"][view]
    else:
        head = rec["views"]["nl"]
    head = head + STEPS_MARK
    if not path:
        return head
    gr, gc = rec["params"]["goal"]
    env = T1Env(rec["params"]) if rel else None
    prev = env.init_state() if rel else None
    lines = []
    for i, (a, s) in enumerate(path, 1):
        if rel:
            dd = env.bfs(prev)
            lines.append(f"还剩{0 if dd is None else dd}步: {a}, "
                         f"走后位置=({s[0]},{s[1]})")
            prev = s
        else:
            lines.append(f"第{i}步: {a}, 走后位置=({s[0]},{s[1]})")
        if chunk > 0 and i % chunk == 0:
            # 实验 9:块末提示重规划。只写当前位置(模型已知),不写距离。
            lines.append(f"[重规划] 当前在 ({s[0]},{s[1]}),"
                         f"请重新判断下一步方向。")
        if summary_every > 0 and i % summary_every == 0:
            d = abs(s[0] - gr) + abs(s[1] - gc)
            lines.append(f"第{i}步摘要: 走后位置=({s[0]},{s[1]}), "
                         f"距目标曼哈顿={d}")
    return head + "\n".join(lines) + "\n"


def cand_text(rec, path, a, s):
    return state_text(rec, path) + \
        f"第{len(path) + 1}步: {a}, 走后位置=({s[0]},{s[1]})\n"


# ---------- 隐状态 / 价值头 ----------

def load_model(root, seed, cond, device, r=None, alpha=None):
    import torch
    from transformers import AutoModelForCausalLM
    from .o1_gate2 import inject_lora, HF_DIR, lora_rank, lora_alpha
    r = r or lora_rank()
    alpha = alpha if alpha is not None else lora_alpha()
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    m.eval()
    inject_lora(m, r=r, alpha=alpha)
    ckpt = os.path.join(root, f"seed{seed}", cond, f"{cond}_lora.pt")
    sd = torch.load(ckpt, map_location="cpu")
    msd = dict(m.named_parameters())
    hit, miss = 0, []
    with torch.no_grad():
        for k, v in sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].dtype))
                hit += 1
            else:
                miss.append(k)
    if hit != len(sd):
        raise RuntimeError(f"[load_model] checkpoint mismatch {hit}/{len(sd)}, missing={miss[:5]}")
    return m.to(device)


def load_full_model(root, seed, cond, device, suffix="_full.pt"):
    """加载全参微调的整模型权重(E23)。与 load_model 分开: 那个只认 LoRA 文件。

    缺文件或键对不上时直接报错,绝不回退到未训练的基座。
    """
    import torch
    from transformers import AutoModelForCausalLM
    from .o1_gate2 import HF_DIR

    ckpt = os.path.join(root, f"seed{seed}", cond, f"{cond}{suffix}")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"[load_full_model] 找不到全参权重: {ckpt}")
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    sd = torch.load(ckpt, map_location="cpu")
    res = m.load_state_dict(sd, strict=False)
    msd = dict(m.named_parameters())
    named = set(msd) | {n for n, _ in m.named_buffers()}
    # lm_head.weight 与词嵌入是同一个矩阵(绑定): 它出现在 state_dict 里,
    # 但不会作为单独的参数出现在 named_parameters 里。只放行这一种别名。
    tied = "lm_head.weight" if getattr(m, "lm_head", None) is not None else None
    extra = [k for k in sd if k not in named and k != tied]
    if res.unexpected_keys or extra:
        raise RuntimeError(f"[load_full_model] 权重不匹配: unexpected={res.unexpected_keys[:4]} "
                           f"extra={extra[:4]}")
    if tied and tied not in sd:
        raise RuntimeError("[load_full_model] 缺少绑定的 lm_head.weight")
    bad = [k for k in res.missing_keys if k in msd]
    if bad:
        raise RuntimeError(f"[load_full_model] 模型里有、权重里没有: {bad[:4]}")
    return m.eval().to(device)


def load_tok():
    from transformers import AutoTokenizer
    from .o1_gate2 import HF_DIR
    return AutoTokenizer.from_pretrained(HF_DIR)


def encode(model, tok, texts, device, batch=8):
    import torch
    old = tok.padding_side
    tok.padding_side = "right"
    outs = []
    with torch.no_grad():
        return _encode_inner(model, tok, texts, device, batch, old, outs)


def _encode_inner(model, tok, texts, device, batch, old, outs):
    import torch
    try:
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            att = enc["attention_mask"].to(device)
            h = model.model(input_ids=ids,
                            attention_mask=att).last_hidden_state
            last = att.sum(1) - 1
            outs.append(h[torch.arange(h.size(0)), last].float().cpu())
    finally:
        tok.padding_side = old
    return torch.cat(outs)


def action_logits(model, tok, text, device, a_ids):
    """在 text(已含 '第k步: ')末尾取四动作 logits。"""
    import torch
    ids = tok(text)["input_ids"]
    with torch.no_grad():
        h = model.model(input_ids=torch.tensor([ids], device=device)
                        ).last_hidden_state[0, -1]
        logits = model.lm_head(h.float())
    return logits[a_ids].float().cpu()


def load_head(dirpath):
    import numpy as np
    z = np.load(os.path.join(dirpath, "head.npz"))
    return z["mean"], z["std"], z["w"], z["b"]


def predict_head(head, X):
    import numpy as np
    mean, std, w, b = head
    return ((X - mean) / std) @ w + b


# ---------- extract ----------

def build_split_states(rec, rng, n_walk=2, max_walk=None):
    """返回 [(text, y, kind, k, path_actions)]。标签=剩余最短距离。"""
    env, gp = gold_path(rec)
    L = len(gp)
    rows, seen = [], set()

    def add(text, y, kind, k, acts):
        if y is None or text in seen:
            return
        seen.add(text)
        rows.append((text, float(y), kind, k, ",".join(acts)))

    # gold 前缀状态(k=0..L)
    for k in range(L + 1):
        path = gp[:k]
        s = env.init_state() if k == 0 else path[-1][1]
        add(state_text(rec, path), env.bfs(s), "gold", k,
            [a for a, _ in path])
    # 每步全部合法候选(gold 前缀 + 1 步)
    for k in range(L):
        path = gp[:k]
        s = env.init_state() if k == 0 else path[-1][1]
        for a in env.legal(s):
            ns = env.step(s, a)
            add(cand_text(rec, path, a, ns), env.bfs(ns), "cand", k + 1,
                [x for x, _ in path] + [a])
    # 随机游走(覆盖偏离 gold 的状态)
    lim = max_walk or max(3, min(L + 3, 14))
    for _ in range(n_walk):
        s = env.init_state()
        path = []
        for _k in range(rng.randint(1, lim)):
            legal = env.legal(s)
            if not legal:
                break
            a = rng.choice(legal)
            s = env.step(s, a)
            path.append((a, s))
            add(state_text(rec, path), env.bfs(s), "walk", len(path),
                [x for x, _ in path])
    return rows


def cmd_extract(args):
    import numpy as np
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tok()
    m = load_model(args.root, args.seed, args.cond, device, r=args.lora_rank)
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    os.makedirs(args.dir, exist_ok=True)
    rng = random.Random(args.seed)
    for sp in args.splits.split(","):
        pool = [r for r in recs if r["split_role"] == sp
                and r["family"] == "T1"
                and not r["answer"].get("unreachable")]
        if sp == "train" and args.n_train:
            pool = rng.sample(pool, min(args.n_train, len(pool)))
        feats, ys, meta = [], [], []
        for i, rec in enumerate(pool):
            rows = build_split_states(rec, rng, n_walk=args.n_walk)
            texts = [x[0] for x in rows]
            X = encode(m, tok, texts, device, batch=args.batch)
            feats.append(X)
            ys += [x[1] for x in rows]
            meta += [{"sample_id": rec["sample_id"],
                      "template_id": rec["template_id"],
                      "split": sp, "kind": x[2], "k": x[3],
                      "path": x[4], "y": x[1]} for x in rows]
            if (i + 1) % 50 == 0:
                print(f"[extract] {sp} {i+1}/{len(pool)} states={len(ys)}",
                      flush=True)
        X = torch.cat(feats).numpy().astype(np.float16)
        y = np.array(ys, dtype=np.float32)
        np.savez(os.path.join(args.dir, f"{sp}.npz"), X=X, y=y)
        with open(os.path.join(args.dir, f"{sp}_meta.jsonl"), "w",
                  encoding="utf-8") as f:
            for x in meta:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"[extract] {sp}: X={X.shape} y_mean={y.mean():.2f}", flush=True)
    print(f"[extract] 完成 → {args.dir}", flush=True)


# ---------- train ----------

def cmd_train(args):
    import numpy as np

    def load(sp):
        z = np.load(os.path.join(args.dir, f"{sp}.npz"))
        meta = [json.loads(l) for l in
                open(os.path.join(args.dir, f"{sp}_meta.jsonl"),
                     encoding="utf-8")]
        return z["X"].astype(np.float32), z["y"], meta

    Xtr, ytr, _ = load("train")
    Xva, yva, _ = load("iid_val")
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mean) / std
    Xva = (Xva - mean) / std

    def r2(y, p):
        return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    best = None
    for lam in (1.0, 10.0, 100.0, 1000.0, 5000.0):
        A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1], dtype=np.float32)
        w = np.linalg.solve(A.astype(np.float64), (Xtr.T @ ytr).astype(np.float64))
        b = ytr.mean() - (Xtr.mean(0) @ w)
        pva = Xva @ w + b
        sc = r2(yva, pva)
        print(f"[train] ridge lam={lam}: iid_val R2={sc:.3f} "
              f"MAE={np.abs(yva - pva).mean():.3f}", flush=True)
        if best is None or sc > best[0]:
            best = (sc, lam, w.astype(np.float32), float(b))
    _, lam, w, b = best
    np.savez(os.path.join(args.dir, "head.npz"), mean=mean.astype(np.float32),
             std=std.astype(np.float32), w=w, b=np.float32(b))
    print(f"[train] 选定 lam={lam}，head → {args.dir}/head.npz", flush=True)

    # 各 split 的 R²/MAE + gold 候选排名准确率
    for sp in args.eval_splits.split(","):
        try:
            X, y, meta = load(sp)
        except FileNotFoundError:
            continue
        Xn = (X - mean) / std
        pred = Xn @ w + b
        print(f"[eval] {sp}: n={len(y)} R2={r2(y, pred):.3f} "
              f"MAE={np.abs(y - pred).mean():.3f}", flush=True)
        groups = {}
        gold_rows = {}
        for i, x in enumerate(meta):
            if x["kind"] == "cand":
                groups.setdefault((x["sample_id"], x["k"]), []).append(i)
            elif x["kind"] == "gold" and x["k"] >= 1:
                gold_rows[(x["sample_id"], x["k"])] = i
        hit = n = 0
        regret = []
        for key, g in groups.items():
            g = list(g)
            if key in gold_rows:
                g.append(gold_rows[key])  # 补上正确动作的候选状态
            if len(g) < 2:
                continue
            yt = y[g]
            if len(set(yt.tolist())) < 2:
                continue  # 所有候选同距(对称),排名无意义
            yp = pred[g]
            n += 1
            if int(g[int(yt.argmin())]) == int(g[int(yp.argmin())]):
                hit += 1
            regret.append(float(yt[int(yp.argmin())] - yt.min()))
        if n:
            print(f"[eval] {sp}: 候选排名 {hit}/{n}={hit/n:.3f} "
                  f"平均 regret={np.mean(regret):.3f} 步 "
                  f"(regret>0 {sum(r>0 for r in regret)}/{n})", flush=True)

    # 曼哈顿启发式基线(不依赖隐状态):同候选集,按 |Δr|+|Δc| 选最小。
    # 这是价值头必须超过的免费基线,否则"隐状态含距离信息"无增量价值。
    for sp in args.eval_splits.split(","):
        try:
            _, y, meta = load(sp)
        except FileNotFoundError:
            continue
        recs = {r["sample_id"]: r for r in
                (json.loads(l) for l in open(os.path.join(
                    args.data, "samples.jsonl"), encoding="utf-8"))}
        groups = {}
        for i, x in enumerate(meta):
            if x["kind"] == "cand" or (x["kind"] == "gold" and x["k"] >= 1):
                groups.setdefault((x["sample_id"], x["k"]), []).append(i)
        hit = n = 0
        regret = []
        for (sid, k), g in groups.items():
            if len(g) < 2:
                continue
            yt = y[g]
            if len(set(yt.tolist())) < 2:
                continue
            env = T1Env(recs[sid]["params"])
            man = []
            for i in g:
                acts = [a for a in meta[i]["path"].split(",") if a]
                s = env.init_state()
                for a in acts:
                    s = env.step(s, a)
                man.append(abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1]))
            j = int(np.argmin(man))
            n += 1
            hit += int(yt[j] == yt.min())
            regret.append(float(yt[j] - yt.min()))
        if n:
            print(f"[baseline] {sp}: 曼哈顿候选排名 {hit}/{n}={hit/n:.3f} "
                  f"平均 regret={np.mean(regret):.3f}", flush=True)


# ---------- filter / search ----------

def _a_ids(tok):
    return {a: tok(" " + a)["input_ids"][0] for a in ACTIONS}


def model_action_probs(model, tok, rec, path, device, aid,
                       summary_every=0, view="nl", align=False):
    """模型在 '第{k+1}步: ' 后的四动作概率。

    align=False(默认,历史口径): prompt 末尾保留尾空格。所有旧评测
      (E12/E16/E17/E18/E19/E20-LM)都用此口径。
    align=True(对齐口径): prompt 末尾不带空格(末 token 为 ':')。Qwen BPE 下训练文本
      "第k步: D" 的空格与动作字母合并成单 token(" D"),序列中不存在独立空格 token 220;
      align=False 会把 220 喂给模型再读其后的 hidden(与训练预测位置错位一位)。
      对齐口径与训练 pred_pos 逐 token 一致,用于零训练复测旧读数是否被错位压低。
    """
    import torch
    suffix = f"第{len(path) + 1}步:" if align else f"第{len(path) + 1}步: "
    text = state_text(rec, path, summary_every=summary_every, view=view) + suffix
    ids = tok(text)["input_ids"]
    with torch.no_grad():
        h = model.model(input_ids=torch.tensor([ids], device=device)
                        ).last_hidden_state[0, -1]
        logits = model.lm_head(h).float()  # lm_head 为 bf16,先投影再转 float
    p = torch.softmax(logits[torch.tensor([aid[a] for a in ACTIONS])], -1)
    return {a: float(p[i]) for i, a in enumerate(ACTIONS)}


def run_filter(model, tok, rec, device, aid, max_steps):
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        p = model_action_probs(model, tok, rec, path, device, aid)
        a = max(legal, key=lambda x: p[x])
        s = env.step(s, a)
        path.append((a, s))
    return [a for a, _ in path]


def run_gate_manh(model, tok, rec, device, aid, max_steps):
    """合法 + 曼哈顿门控(零训练、无 BFS/oracle)。

    若存在合法动作使曼哈顿距离严格减小, 把选择集限制在"曼哈顿最小"的动作上,
    再由模型概率排名; 否则回退到全部合法动作(被迫绕路)。
    gate 题不做门控(先去开关再进门的绕路天然违反曼哈顿下降)。
    """
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []

    def man(st):
        return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])

    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if not env.gate:
            cur = man(s)
            best = min(man(env.step(s, a)) for a in legal)
            if best < cur:
                cand = [a for a in legal if man(env.step(s, a)) == best]
        p = model_action_probs(model, tok, rec, path, device, aid)
        a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        path.append((a, s))
    return [a for a, _ in path]


def run_gate_manh2(model, tok, rec, device, aid, max_steps):
    """曼哈顿门控 + 2 步前瞻破并列(零训练、无 BFS/oracle)。

    第 1 层: 只在曼哈顿最小(且严格减小)的合法动作里选;
    若并列 >1, 第 2 层: 比较各候选的下一状态再走一步后的最小曼哈顿值,
    只保留第 2 层最小者; 仍并列才交给模型概率。
    gate 题不做门控(绕开关违反曼哈顿下降)。
    """
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []

    def man(st):
        return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])

    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if not env.gate:
            cur = man(s)
            m1 = {a: man(env.step(s, a)) for a in legal}
            best = min(m1.values())
            if best < cur:
                cand = [a for a in legal if m1[a] == best]
                if len(cand) > 1:
                    m2 = {}
                    for a in cand:
                        s1 = env.step(s, a)
                        l1 = env.legal(s1)
                        m2[a] = (min(man(env.step(s1, x)) for x in l1)
                                 if l1 else 10 ** 6)
                    b2 = min(m2.values())
                    cand = [a for a in cand if m2[a] == b2]
        p = model_action_probs(model, tok, rec, path, device, aid)
        a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        path.append((a, s))
    return [a for a, _ in path]


def run_gate_beam(model, tok, rec, device, aid, max_steps):
    """曼哈顿门控 + 并列候选内 2 步模型概率 beam(零训练、无 BFS/oracle)。

    门控选出曼哈顿最小候选;若并列 >1, 对每个候选再算"在该候选真实
    落点处模型四动作概率的最大值", 以 p(a1)*max_a2 p(a2|s1) 排序。
    """
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []

    def man(st):
        return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])

    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if not env.gate:
            cur = man(s)
            m1 = {a: man(env.step(s, a)) for a in legal}
            best = min(m1.values())
            if best < cur:
                cand = [a for a in legal if m1[a] == best]
        if len(cand) == 1:
            a = cand[0]
        elif not env.gate and len(cand) > 1 and man(s) > 0:
            p1 = model_action_probs(model, tok, rec, path, device, aid)
            score = {}
            for x in cand:
                s1 = env.step(s, x)
                l1 = env.legal(s1)
                if not l1:
                    score[x] = 0.0
                    continue
                q = model_action_probs(model, tok, rec,
                                       path + [(x, s1)], device, aid)
                score[x] = p1[x] * max(q[y] for y in l1)
            a = max(cand, key=lambda x: score[x])
        else:
            p = model_action_probs(model, tok, rec, path, device, aid)
            a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        path.append((a, s))
    return [a for a, _ in path]


def _rollout_score(env, s0, max_steps=60):
    """纯符号 novisit 贪心曼哈顿 rollout 的计分(零模型、无 BFS/oracle)。
    分级口径(与可行性验证一致): (到目标, 存活降距步数) 字典序——
    到目标 > 活得久 > 早停; 死路与卡住同价(都按已走降距步数计)。"""
    s = s0
    seen = {s0}
    n = 0
    for _ in range(max_steps):
        if env.is_goal(s):
            return (1, n)
        legal = [a for a in env.legal(s) if env.step(s, a) not in seen]
        if not legal:
            return (0, n)
        cur = abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])
        ms = {a: abs(env.step(s, a)[0] - env.goal[0])
              + abs(env.step(s, a)[1] - env.goal[1]) for a in legal}
        m = min(ms.values())
        if m >= cur:
            return (0, n)
        a = min(x for x in legal if ms[x] == m)
        s = env.step(s, a)
        seen.add(s)
        n += 1
    return (0, n)


def run_gate_rollout(model, tok, rec, device, aid, max_steps,
                     skip_forward=False):
    """曼哈顿门控 + 并列候选 rollout 破并列(零训练、无 BFS/oracle)。

    门控后若候选并列 >1, 对每个候选的落点做纯符号 rollout 计分,
    只保留最高分(并列才交还模型概率)。gate/开关题不做门控与 rollout
    (先绕去开关天然违反曼哈顿下降)。
    """
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []

    def man(st):
        return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])

    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if not env.gate:
            cur = man(s)
            m1 = {a: man(env.step(s, a)) for a in legal}
            best = min(m1.values())
            if best < cur:
                cand = [a for a in legal if m1[a] == best]
            if len(cand) > 1:
                sc = {x: _rollout_score(env, env.step(s, x)) for x in cand}
                b = max(sc.values())
                tied = [x for x in cand if sc[x] == b]
                if len(tied) < len(cand):
                    cand = tied
        if len(cand) == 1 and skip_forward:
            # 对照臂用:候选唯一时跳过模型前向(不含禁回访)
            a = cand[0]
        else:
            p = model_action_probs(model, tok, rec, path, device, aid)
            a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        path.append((a, s))
    return [a for a, _ in path]


def _rollout_score_nv(env, s0, max_steps=80, slack=20):
    """不早停版 rollout 计分(禁回访 + 曼哈顿最小,无降距也继续走)。

    与 `_rollout_score` 的区别:后者一旦无法降距就返回 (0, n),
    在大网格稀疏障碍里极早触发 ⇒ 候选分数大面积并列(深带 59.7%)。
    本版允许在"无法降距"后继续走 `slack` 步(横移/绕行),再判死。

    `slack` 是性能与判别力的折中:
      - slack=0 等价于 `_rollout_score`(并列最多,但最快)
      - slack=20 在深带能把并列从 59.7% 降到 53.1%(实测),
        代价是每步 rollout 最多多走 20 步。
      - max_steps=80 足够:深带 topt 中位 42,80 步已能区分"能到"与"到不了"。
    """
    s = s0
    seen = {s0}
    n = 0
    idle = 0
    for _ in range(max_steps):
        if env.is_goal(s):
            return (1, n)
        legal = [a for a in env.legal(s) if env.step(s, a) not in seen]
        if not legal:
            return (0, n)
        cur = abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])
        best = min(legal, key=lambda x: abs(env.step(s, x)[0] - env.goal[0])
                   + abs(env.step(s, x)[1] - env.goal[1]))
        nxt = env.step(s, best)
        ncur = abs(nxt[0] - env.goal[0]) + abs(nxt[1] - env.goal[1])
        if ncur >= cur:
            idle += 1
            if idle > slack:
                return (0, n)
        else:
            idle = 0
        s = nxt
        seen.add(s)
        n += 1
    return (0, n)


def run_gate_nv(model, tok, rec, device, aid, max_steps, visited_ban=True):
    """门控 + **禁回访** + rollout 破并列(零训练、无 BFS/oracle)。

    动机(2026-12-04 深夜,来自 Laya/Snake 交接文档 §6.1 第 5 条的转化):
      零模型实测,深带上"曼哈顿 + 禁回访"这个 5 行启发式 = 7/50 = 0.140,
      **高于 v8 模型的 0.08(自由)/ 0.10(协议)**。
      ⇒ 深带的主要缺口不是"算不对距离",而是**不记忆已访问状态**。

    与 `run_gate_rollout` 的差别只有两处:
      1. 候选集里剔除"走到已访问状态"的动作(若无可用才放开);
      2. 并列打分用 `_rollout_score_nv`(不早停),替代一停即止的版本。
    门题(gate)仍不做门控 —— 先绕去开关天然违反曼哈顿下降。
    """
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    seen = {s}

    def man(st):
        return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])

    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if visited_ban and not env.gate:
            nv = [a for a in legal if env.step(s, a) not in seen]
            if nv:
                cand = nv
        if not env.gate:
            cur = man(s)
            m1 = {a: man(env.step(s, a)) for a in cand}
            best = min(m1.values())
            if best < cur:
                cand = [a for a in cand if m1[a] == best]
            if len(cand) > 1:
                sc = {x: _rollout_score_nv(env, env.step(s, x)) for x in cand}
                b = max(sc.values())
                tied = [x for x in cand if sc[x] == b]
                if len(tied) < len(cand):
                    cand = tied
        if len(cand) == 1:
            # 候选已唯一 ⇒ 不必算模型概率(省一次全序列前向,深带单步可省 1-3s)
            a = cand[0]
        else:
            p = model_action_probs(model, tok, rec, path, device, aid)
            a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        seen.add(s)
        path.append((a, s))
    return [a for a, _ in path]


def run_gate_nv2(model, tok, rec, device, aid, max_steps):
    """门控 + **软禁回访** + rollout 破并列(零训练、无 BFS/oracle)。

    与 `run_gate_nv` 的唯一区别:**禁回访是打分偏好,不是候选剔除。**

    动机(2026-12-05 凌晨,`gate_nv` 带内 0.27 vs `gate_rollout` 0.74 的诊断):
      硬剔除"走到已访问状态"的动作,会误删 gold 动作:
        带内 30/1044 = 2.9%,深带 93/2155 = 4.3%
      而 gold **路径**本身从不需要回访(0/50 两带)。
      ⇒ 损伤来自"执行偏离后,gold 下一步恰好回到刚离开的格子"。
      ⇒ 所以不能硬剔除,只能**在打分上惩罚**,且惩罚只在"不损害曼哈顿下降"时生效。

    规则:
      1. 门控(曼哈顿最小)照旧;
      2. 门控后若仍并列,把"走到已访问状态"的候选排到后面(不是删掉);
      3. 若所有候选都已访问,则全部保留;
      4. rollout 破并列用 `_rollout_score_nv`(带 slack 的版本)。
    """
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    seen = {s}

    def man(st):
        return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])

    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if not env.gate:
            cur = man(s)
            m1 = {a: man(env.step(s, a)) for a in legal}
            best = min(m1.values())
            if best < cur:
                cand = [a for a in legal if m1[a] == best]
            if len(cand) > 1:
                # 软偏好:未访问的排前面,但仍保留已访问的作为后备
                fresh = [a for a in cand if env.step(s, a) not in seen]
                if fresh:
                    cand = fresh
                if len(cand) > 1:
                    sc = {x: _rollout_score_nv(env, env.step(s, x)) for x in cand}
                    b = max(sc.values())
                    tied = [x for x in cand if sc[x] == b]
                    if len(tied) < len(cand):
                        cand = tied
        if len(cand) == 1:
            a = cand[0]
        else:
            p = model_action_probs(model, tok, rec, path, device, aid)
            a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        seen.add(s)
        path.append((a, s))
    return [a for a, _ in path]


def run_gate_osc(model, tok, rec, device, aid, max_steps, window=6):
    """门控 + **振荡触发的自适应禁回访**(零训练、无 BFS/oracle)。

    动机(2026-12-05,§14):
      全程禁回访(`run_gate_nv`)在深带 rooms 有正收益(+3 题),但带内净亏 −20 题。
      原因:带内题短,模型在振荡步上有足够预算靠模型概率选对(gate_rollout 带内
      rooms 0.65);禁回访剥夺了这个机会。
      ⇒ 正确形状:**只有真的在振荡时才禁**。

    规则:
      1. 门控(曼哈顿最小)照旧;
      2. 检查最近 `window` 步的状态序列,若出现"周期 2"(s[t]==s[t-2])
         或任何状态在窗口内重复 ⇒ 进入/维持"振荡模式";
      3. 振荡模式下才禁回访(剔除走到已访问状态的动作);
      4. rollout 破并列用 `_rollout_score_nv`。
    ⇒ 不振荡的题行为等同 `run_gate_rollout`(带内不掉);
      振荡的题行为等同 `run_gate_nv`(深带 rooms 保住)。
    """
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    seen = {s}
    hist = [s]
    osc = False

    def man(st):
        return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])

    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        # 振荡检测:最近 window 步内有重复状态(含周期 2)
        tail = hist[-(window + 1):]
        osc = len(tail) != len(set(tail))
        cand = legal
        if osc and not env.gate:
            nv = [a for a in legal if env.step(s, a) not in seen]
            if nv:
                cand = nv
        if not env.gate:
            cur = man(s)
            m1 = {a: man(env.step(s, a)) for a in cand}
            best = min(m1.values())
            if best < cur:
                cand = [a for a in cand if m1[a] == best]
            if len(cand) > 1:
                sc = {x: _rollout_score_nv(env, env.step(s, x)) for x in cand}
                b = max(sc.values())
                tied = [x for x in cand if sc[x] == b]
                if len(tied) < len(cand):
                    cand = tied
        if len(cand) == 1:
            a = cand[0]
        else:
            p = model_action_probs(model, tok, rec, path, device, aid)
            a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        seen.add(s)
        hist.append(s)
        path.append((a, s))
    return [a for a, _ in path]


def run_search(model, tok, rec, device, aid, head, max_steps, gamma=0.0):
    import numpy as np
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    visited = {s}
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = [a for a in env.legal(s) if env.step(s, a) not in visited]
        if not legal:
            legal = env.legal(s)
        if not legal:
            break
        texts = [cand_text(rec, path, a, env.step(s, a)) for a in legal]
        X = encode(model, tok, texts, device).numpy().astype(np.float32)
        pred = predict_head(head, X)
        p = model_action_probs(model, tok, rec, path, device, aid)
        scores = [pred[i] - gamma * __import__("math").log(max(p[a], 1e-9))
                  for i, a in enumerate(legal)]
        a = legal[int(min(range(len(legal)), key=lambda i: scores[i]))]
        s = env.step(s, a)
        visited.add(s)
        path.append((a, s))
    return [a for a, _ in path]


def run_manhattan(rec, max_steps, variant="greedy"):
    """曼哈顿启发式搜索(零模型、零价值头):每步选使 |Δr|+|Δc| 最小的合法动作。
    variant='greedy' 允许立即回退(可能振荡);
            'novisit' 禁止进入已访问状态(必须探索)。"""
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    visited = {s}
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if variant == "novisit":
            nv = [a for a in legal if env.step(s, a) not in visited]
            if nv:
                legal = nv
        if not legal:
            break
        a = min(legal, key=lambda x: (
            abs(env.step(s, x)[0] - env.goal[0])
            + abs(env.step(s, x)[1] - env.goal[1])))
        s = env.step(s, a)
        visited.add(s)
        path.append((a, s))
    return [a for a, _ in path]


def eval_actions(rec, actions):
    from . import t1_path
    v = t1_path.verify(rec["params"], actions)
    return bool(v["ok"] and v.get("optimal")), v


def cmd_filter(args):
    import torch
    os.makedirs(args.dir, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tok()
    m = load_model(args.root, args.seed, args.cond, device, r=args.lora_rank)
    aid = _a_ids(tok)
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    out = {}
    for sp in args.splits.split(","):
        pool = [r for r in recs if r["split_role"] == sp
                and r["family"] == "T1"]
        n_ok = 0
        for i, rec in enumerate(pool):
            if args.gate_rollout:
                runner = run_gate_rollout
            elif args.gate_beam:
                runner = run_gate_beam
            elif args.gate_manh2:
                runner = run_gate_manh2
            elif args.gate_manh:
                runner = run_gate_manh
            elif args.gate_nv:
                runner = run_gate_nv
            else:
                runner = run_filter
            acts = runner(m, tok, rec, device, aid, max_steps=args.max_steps)
            ok, _ = eval_actions(rec, acts)
            n_ok += int(ok)
            if args.dump:
                out[rec["sample_id"]] = acts
            if (i + 1) % 20 == 0:
                print(f"[filter] {sp} {i+1}/{len(pool)} ok={n_ok}", flush=True)
        print(f"[filter] {sp}: {n_ok}/{len(pool)} = {n_ok/max(len(pool),1):.3f}",
              flush=True)
        out[f"__{sp}"] = {"n": len(pool), "ok": n_ok}
    if args.dump:
        with open(os.path.join(args.dir, "filter_actions.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


def cmd_search(args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tok()
    m = load_model(args.root, args.seed, args.cond, device, r=args.lora_rank)
    aid = _a_ids(tok)
    head = load_head(args.dir)
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    out = {}
    for sp in args.splits.split(","):
        pool = [r for r in recs if r["split_role"] == sp
                and r["family"] == "T1"]
        n_ok, n_greedy, n_len = 0, 0, 0
        for i, rec in enumerate(pool):
            acts = run_search(m, tok, rec, device, aid, head,
                              max_steps=args.max_steps, gamma=args.gamma)
            ok, _ = eval_actions(rec, acts)
            n_ok += int(ok)
            n_len += len(acts)
            if args.dump:
                out[rec["sample_id"]] = acts
            if (i + 1) % 10 == 0:
                print(f"[search] {sp} {i+1}/{len(pool)} ok={n_ok}", flush=True)
        print(f"[search] {sp}: {n_ok}/{len(pool)} = "
              f"{n_ok/max(len(pool),1):.3f} 平均步数={n_len/max(len(pool),1):.1f}",
              flush=True)
        out[f"__{sp}"] = {"n": len(pool), "ok": n_ok}
    if args.dump:
        with open(os.path.join(args.dir, "search_actions.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


def cmd_manhattan(args):
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    out = {}
    for variant in ("greedy", "novisit"):
        for sp in args.splits.split(","):
            pool = [r for r in recs if r["split_role"] == sp
                    and r["family"] == "T1"]
            n_ok, n_len = 0, 0
            for rec in pool:
                acts = run_manhattan(rec, max_steps=args.max_steps,
                                     variant=variant)
                ok, _ = eval_actions(rec, acts)
                n_ok += int(ok)
                n_len += len(acts)
                if args.dump:
                    out[f"{variant}|{rec['sample_id']}"] = acts
            print(f"[manhattan:{variant}] {sp}: {n_ok}/{len(pool)} = "
                  f"{n_ok/max(len(pool),1):.3f} "
                  f"平均步数={n_len/max(len(pool),1):.1f}", flush=True)
            out[f"__{variant}|{sp}"] = {"n": len(pool), "ok": n_ok}
    if args.dump:
        os.makedirs(args.dir, exist_ok=True)
        with open(os.path.join(args.dir, "manhattan_actions.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("extract", "train", "filter", "search",
                                     "manhattan"))
    ap.add_argument("--root", default="out_v5")
    ap.add_argument("--data", default="data/pilot_v5")
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--splits", default="ood_comp,ood_len")
    ap.add_argument("--eval-splits", default="iid_val,ood_comp,ood_len")
    ap.add_argument("--dir", default="out_t1_value")
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-walk", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--gate-manh", action="store_true",
                    help="filter 模式改用曼哈顿门控(合法集内再按曼哈顿最小筛选)")
    ap.add_argument("--gate-manh2", action="store_true",
                    help="曼哈顿门控 + 2 步前瞻破并列")
    ap.add_argument("--gate-beam", action="store_true",
                    help="曼哈顿门控 + 并列候选内 2 步模型概率 beam")
    ap.add_argument("--gate-rollout", action="store_true",
                    help="曼哈顿门控 + 并列候选 rollout 破并列(纯符号)")
    ap.add_argument("--gate-nv", action="store_true",
                    help="门控 + 禁回访 + 不早停 rollout 破并列(纯符号、无 oracle)。"
                         "2026-12-04 深夜新增:零模型实测深带 0.140 > v8 的 0.08/0.10。")
    ap.add_argument("--lora-rank", type=int, default=16,
                    help="D 系 r64 臂 ckpt 须配 64,默认 16=历史臂")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.mode == "extract":
        cmd_extract(args)
    elif args.mode == "train":
        cmd_train(args)
    elif args.mode == "filter":
        cmd_filter(args)
    elif args.mode == "manhattan":
        cmd_manhattan(args)
    else:
        cmd_search(args)


if __name__ == "__main__":
    main()
