# -*- coding: utf-8 -*-
"""E21 (路线 B): 2D+D4 逐步自回归四邻距离锚点 + 动作联合微调 (Hydrogen §6 规格)。

核心机制(区别于 E20 并行回归头):
  - 训练期在每一步 T1 动作前,用求解器真值 (T1Env.bfs) 监督模型先显式写出四邻距离锚点,
    再输出动作与走后位置:
      第k步: 四邻D: U=12,D=14,L=X,R=10 -> 动作: R, 走后位置=(r,c)
    其中合法可达格写剩余最短步数 int(bfs(next)) (或 --anchor-mode delta 写相对差 ΔD);
    非法动作(越界/障碍/未开锁门)写 X;合法但不可达写 INF。
  - T2/T4 与不可达样本保持原 cot_lines 格式不变,与 E18-ce-margin / E20 同数据源
    (data/mix_M50_d4_g2d, --view nl_grid2d),无需重新生成大数据集。
  - 推理期 100% 自回归生成四邻锚点再选动作(零表 / 零 BFS / 零 Oracle),
    历史步锚点保留在 KV cache 上下文中,形成跨步显式值记忆。
  - 默认 --ctx 3072(2D 网格最长 ~1593 tokens + 30 步锚点 ~660 tokens ≈ 2250,避免 2048 截断)。

用法(本地 / VPS):
  python -m harpll.train_e21_anchor --selftest
  python -m harpll.train_e21_anchor --audit-len --data data/mix_M50_d4_g2d --view nl_grid2d --ctx 3072
  python -m harpll.train_e21_anchor --data data/mix_M50_d4_g2d --out out_e21/anchor \
      --view nl_grid2d --epochs 6 --ctx 3072 --micro-batch 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll.t1_value import ACTIONS, T1Env

ANCHOR_PREFIX = "四邻D: "
# 生成前缀用(无尾空格): "四邻D: " 的尾空格在 Qwen 分词里单独成 token(220),
# 而训练文本中 "四邻D: U=..." 的空格与 'U' 合并为 token 533(" U") ⇒ 若前缀带尾空格,
# 评测输入前缀 token 与训练序列错位一位。改为给到 "四邻D:"(无空格),由模型自回归生成
# 带前导空格的第一个锚点 token,再拼接 " -> 动作: "。
ANCHOR_HEAD = "四邻D:"
ANCHOR_SEP = " -> 动作: "
STEPS_MARK = "\n步骤：\n"
# 与 o1_gate2.ANS_MARK(全角冒号、无尾空格)一致,保证 E21 与 E18/E20 语料同格式。
ANS_MARK = "\n答案："

_PAIR_RE = re.compile(r"\b([UDLR])\s*=\s*(INF|X|[+-]?\d+)\b")


# ---------------------------------------------------------------------------
# 纯 Python 锚点构造、解析与文本对齐(零 torch 依赖,便于本地/单测直接调用)

def anchor_values(env: T1Env, s: tuple[int, int, bool],
                  mode: str = "abs") -> dict[str, int | str]:
    """计算状态 s 的四邻距离真值(仅用于训练监督与离线诊断,推理绝不调用)。

    mode="abs"  : 合法可达格为 D(δ(s,a)) = env.bfs(next) (非负整数);
    mode="delta": 合法可达格为 ΔD = D(δ(s,a)) - D(s) (带符号整数,最优=-1)。
    非法动作返回 "X";合法但不可达返回 "INF"。
    """
    if mode not in ("abs", "delta"):
        raise ValueError(f"未知 anchor_mode: {mode}")
    legal = set(env.legal(s))
    d0 = env.bfs(s) if mode == "delta" else None
    out: dict[str, int | str] = {}
    for a in ACTIONS:
        if a not in legal:
            out[a] = "X"
            continue
        d1 = env.bfs(env.step(s, a))
        if d1 is None or (mode == "delta" and d0 is None):
            out[a] = "INF"
        elif mode == "abs":
            out[a] = int(d1)
        else:
            out[a] = int(d1 - d0)
    return out


def format_anchor(vals: dict[str, int | str], mode: str = "abs") -> str:
    """将四邻字典格式化为紧凑单行: 'U=12,D=14,L=X,R=10'。"""
    parts = []
    for a in ACTIONS:
        v = vals[a]
        if isinstance(v, int) and mode == "delta" and v > 0:
            parts.append(f"{a}=+{v}")
        else:
            parts.append(f"{a}={v}")
    return ",".join(parts)


def parse_anchor(text: str) -> dict[str, int | str | None]:
    """解析模型自回归生成的四邻锚点文本。

    返回 {a: int | "X" | "INF" | None},缺失或格式损坏的方向为 None。
    """
    head = text.split("->", 1)[0].split("\n", 1)[0]
    found: dict[str, int | str | None] = {a: None for a in ACTIONS}
    for m in _PAIR_RE.finditer(head):
        d, raw = m.group(1), m.group(2)
        if raw in ("X", "INF"):
            found[d] = raw
        else:
            try:
                found[d] = int(raw)
            except ValueError:
                found[d] = None
    return found


def anchor_argmin(parsed: dict[str, int | str | None],
                  legal: list[str] | None = None) -> list[str]:
    """从解析后的四邻锚点中取出最小数值对应的动作列表(可能并列)。"""
    cand_acts = list(legal) if legal is not None else list(ACTIONS)
    nums = {a: parsed[a] for a in cand_acts if isinstance(parsed.get(a), int)}
    if not nums:
        return []
    m = min(nums.values())
    return [a for a in cand_acts if nums.get(a) == m]


def anchor_cot_lines(rec: dict, start: int = 1,
                     anchor_mode: str = "abs") -> list[str]:
    """将单条样本的 gold 轨迹展开为路线 B 步骤行列表。

    T1 可达样本: 每步带四邻距离锚点;
    T2/T4 或不可达样本: 回退原 o1_cot.cot_lines 保持混合训练分布一致。
    """
    fam, a = rec["family"], rec["answer"]
    if a.get("unreachable"):
        return []
    if fam != "T1":
        from harpll.o1_cot import cot_lines
        return cot_lines(rec, start)
    env = T1Env(rec["params"])
    s = env.init_state()
    out = []
    for k, act in enumerate(a["actions"], start):
        vals = anchor_values(env, s, mode=anchor_mode)
        anc_str = format_anchor(vals, mode=anchor_mode)
        s = env.step(s, act)
        out.append(
            f"第{k}步: {ANCHOR_PREFIX}{anc_str}{ANCHOR_SEP}{act}, "
            f"走后位置=({s[0]},{s[1]})"
        )
    return out


def state_text_anchor(rec: dict,
                      history: list[tuple[str, str, tuple[int, int]]],
                      view: str = "nl_grid2d") -> str:
    """构造推理期的历史上下文文本(严格禁止静默回退 nl)。

    history: [(anchor_str, act, (r, c)), ...],全部来自模型自身历史输出。
    """
    views = rec.get("views") or {}
    if view and view != "nl":
        if view not in views:
            raise KeyError(
                f"样本 {rec.get('sample_id')} 缺少指定视角 '{view}' "
                f"(已有: {sorted(views.keys())})"
            )
        head = views[view]
    else:
        head = views["nl"]
    lines = [
        f"第{k}步: {ANCHOR_PREFIX}{anc}{ANCHOR_SEP}{act}, 走后位置=({pos[0]},{pos[1]})"
        for k, (anc, act, pos) in enumerate(history, 1)
    ]
    body = ("\n".join(lines) + "\n") if lines else ""
    return head + STEPS_MARK + body


def step_prompt_prefix(rec: dict,
                       history: list[tuple[str, str, tuple[int, int]]],
                       view: str = "nl_grid2d") -> str:
    """构造第 k 步自回归生成四邻锚点的输入前缀(与训练文本逐字节/逐 token 对齐)。

    注意末尾用 ANCHOR_HEAD("四邻D:", 无尾空格)而不是 ANCHOR_PREFIX("四邻D: "):
    后者尾空格在 Qwen 分词里成独立 token 220,与训练序列中 ' U'(533) 的边界错位。
    """
    k = len(history) + 1
    return state_text_anchor(rec, history, view=view) + f"第{k}步: {ANCHOR_HEAD}"


def full_train_text(rec: dict, view: str = "nl_grid2d",
                    anchor_mode: str = "abs") -> tuple[str, str, str]:
    """返回 (prompt_head, completion_text, used_view)。"""
    from harpll import pilot as cpu_pilot
    views = rec.get("views") or {}
    if rec.get("family") == "T1":
        if view and view != "nl":
            if view not in views:
                raise KeyError(
                    f"T1 样本 {rec.get('sample_id')} 缺少指定视角 '{view}'"
                )
            used_v = view
        else:
            used_v = "nl"
    else:
        used_v = view if (view and view in views) else "nl"

    head = views[used_v]
    lines = anchor_cot_lines(rec, 1, anchor_mode=anchor_mode)
    ans = cpu_pilot.answer_text(rec)
    if lines:
        cpl = STEPS_MARK + "\n".join(lines) + "\n" + ANS_MARK + ans
    else:
        cpl = ANS_MARK + ans
    return head, cpl, used_v


def locate_anchor_action_tokens(rec: dict, tok, view: str = "nl_grid2d",
                                anchor_mode: str = "abs"):
    """利用 offset_mapping 精确定位路线 B 文本中每一步的动作 token 下标。

    与 soft_target.locate_action_tokens 类似,但通过锚定 ' -> 动作: ' 避免与
    '四邻D: U=...,D=...,L=...,R=...' 中的方向字母混淆。
    返回 (info, ids_txt, full_text),其中 info[ti] = (star_tuple, bad_tuple, gold_idx)。
    """
    head, cpl, _ = full_train_text(rec, view=view, anchor_mode=anchor_mode)
    text = head + cpl
    enc = tok(text, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]

    env = T1Env(rec["params"])
    s = env.init_state()
    actions = rec["answer"]["actions"]
    act2i = {a: i for i, a in enumerate(ACTIONS)}
    info = {}
    search_from = len(head)

    for k, gold_a in enumerate(actions, 1):
        line_hdr = f"第{k}步: {ANCHOR_PREFIX}"
        p_line = text.find(line_hdr, search_from)
        if p_line < 0:
            raise RuntimeError(f"找不到步骤行 {line_hdr} @ {rec.get('sample_id')}")
        p_sep = text.find(ANCHOR_SEP, p_line)
        if p_sep < 0:
            raise RuntimeError(f"找不到分隔符 {ANCHOR_SEP} @ {rec.get('sample_id')} step {k}")
        ch_act = p_sep + len(ANCHOR_SEP)
        if text[ch_act] != gold_a:
            raise RuntimeError(
                f"动作字符不匹配 @ {rec.get('sample_id')} step {k}: "
                f"got {text[ch_act]!r} want {gold_a!r}"
            )
        ti = next(
            (i for i, (a, b) in enumerate(offs) if a <= ch_act < b),
            None,
        )
        if ti is None:
            raise RuntimeError(f"无法映射动作 token @ {rec.get('sample_id')} step {k}")

        d0 = env.bfs(s)
        legal = env.legal(s)
        star, bad = [], []
        for a in legal:
            d1 = env.bfs(env.step(s, a))
            if d0 is not None and d1 is not None and d1 == d0 - 1:
                star.append(act2i[a])
            else:
                bad.append(act2i[a])
        info[ti] = (tuple(star), tuple(bad), act2i[gold_a])
        s = env.step(s, gold_a)
        search_from = ch_act + 1
    return info, ids, text


# ---------------------------------------------------------------------------
# 数据装载与长度审计

def build_rows_e21(data_dir: str, tok, split_role: str, seed: int,
                   view: str = "nl_grid2d", ctx: int = 3072,
                   anchor_mode: str = "abs") -> list[dict]:
    """读取 samples.jsonl 并构造路线 B 训练行(含动作 pred_pos 标注与截断统计)。"""
    path = os.path.join(data_dir, "samples.jsonl")
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    recs = [r for r in recs if r.get("split_role") == split_role]

    out = []
    n_t1 = n_ann = n_trunc = max_len = 0
    for r in recs:
        head, cpl, used_v = full_train_text(r, view=view, anchor_mode=anchor_mode)
        if view and r.get("family") == "T1" and used_v != view:
            raise RuntimeError(f"视角静默回退: {r.get('sample_id')} v={used_v} want={view}")
        full_txt = head + cpl
        head_ids = tok(head)["input_ids"]
        full_ids = tok(full_txt)["input_ids"] + [tok.eos_token_id]
        n_cpl = max(1, len(full_ids) - len(head_ids))
        max_len = max(max_len, len(full_ids))

        off = 0
        if ctx and len(full_ids) > ctx:
            n_trunc += 1
            off = len(full_ids) - ctx
            seq = full_ids[off:]
            n_cpl = min(n_cpl, len(seq) - 1)
        else:
            seq = full_ids

        ann = {}
        if r.get("family") == "T1" and not r["answer"].get("unreachable"):
            n_t1 += 1
            info, ids_txt, _ = locate_anchor_action_tokens(
                r, tok, view=used_v, anchor_mode=anchor_mode
            )
            if full_ids != ids_txt + [tok.eos_token_id]:
                raise RuntimeError(f"token 化不一致: {r.get('sample_id')}")
            for ti, triple in info.items():
                p = ti - 1 - off
                if 0 <= p < len(seq) - 1:
                    ann[p] = triple
            n_ann += len(ann)
        out.append({"seq": seq, "n_cpl": n_cpl, "v": used_v, "rec": r, "ann": ann})

    print(
        f"[E21] split={split_role} rows={len(out)} T1={n_t1} 动作标注={n_ann} "
        f"max_tok={max_len} trunc(>{ctx})={n_trunc}",
        flush=True,
    )
    return out


def audit_lengths(data_dir: str, eval_dirs: list[str], tok,
                  view: str = "nl_grid2d", anchor_mode: str = "abs",
                  ctx: int = 3072) -> dict:
    """零 GPU 长度门禁: 统计训练集与评测集在路线 B 锚点格式下的 token 分布。"""
    report = {}
    targets = [("train", data_dir, "train")]
    for ed in eval_dirs:
        if os.path.exists(os.path.join(ed, "samples.jsonl")):
            targets.append((os.path.basename(ed), ed, None))

    for name, ddir, split_filter in targets:
        p = os.path.join(ddir, "samples.jsonl")
        if not os.path.exists(p):
            print(f"[E21:audit] 跳过不存在的目录: {ddir}", flush=True)
            continue
        with open(p, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        if split_filter:
            recs = [r for r in recs if r.get("split_role") == split_filter]
        lens = []
        for r in recs:
            head, cpl, _ = full_train_text(r, view=view, anchor_mode=anchor_mode)
            n = len(tok(head + cpl)["input_ids"]) + 1
            lens.append(n)
        lens.sort()
        if not lens:
            continue
        p95 = lens[int(0.95 * (len(lens) - 1))]
        p99 = lens[int(0.99 * (len(lens) - 1))]
        over_2048 = sum(1 for x in lens if x > 2048)
        over_ctx = sum(1 for x in lens if x > ctx)
        stat = {
            "n": len(lens),
            "p95": p95,
            "p99": p99,
            "max": lens[-1],
            "over_2048": over_2048,
            f"over_{ctx}": over_ctx,
        }
        report[name] = stat
        print(
            f"[E21:audit] {name:18s} n={len(lens):4d} p95={p95:4d} p99={p99:4d} "
            f"max={lens[-1]:4d} >2048:{over_2048:3d} >{ctx}:{over_ctx:3d}",
            flush=True,
        )
    return report


# ---------------------------------------------------------------------------
# 训练主循环(复用 E18-ce-margin 的纯 CE + 可选 Margin 损失)

def train_arm(seed: int, data_dir: str, tok, cfg, device: str):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    from harpll.o1_gate2 import HF_DIR, inject_lora
    from harpll.t1_value import _a_ids
    from harpll.train_e18_soft import batch_loss, episode_order_e18, pad_batch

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

    print(
        f"[E21:{cfg.anchor_mode}@{seed}] ctx={cfg.ctx} lr={cfg.lr} "
        f"lam={cfg.margin_lambda} gamma={cfg.margin_gamma} "
        f"trainable={sum(p.numel() for p in params)}",
        flush=True,
    )

    for ep in range(cfg.epochs):
        rows = build_rows_e21(
            data_dir, tok, "train", seed=1000 + ep,
            view=cfg.view, ctx=cfg.ctx, anchor_mode=cfg.anchor_mode,
        )
        order = episode_order_e18(rows, rng)
        micro = cfg.micro_batch or 1
        accum = max(1, 8 // micro)
        opt.zero_grad()
        done = False

        for bi, i0 in enumerate(range(0, len(order), micro)):
            chunk = order[i0:i0 + micro]
            ids, att, msk = pad_batch(chunk, tok)
            ids, att, msk = ids.to(device), att.to(device), msk.to(device)
            h = m.model(input_ids=ids, attention_mask=att).last_hidden_state
            loss, ce_m, hi_m, nact = batch_loss(
                chunk, ids, att, msk, h, head_w, aid_t,
                float(cfg.margin_gamma), float(cfg.margin_lambda),
                use_soft=False,
            )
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
                    raise RuntimeError(f"NaN@E21@seed{seed}@step{step}")
                if step % 20 == 0:
                    print(
                        f"[E21@{seed}] ep{ep + 1} step{step} "
                        f"loss={float(loss):.4f} ce={float(ce_m):.4f} "
                        f"hinge={float(hi_m):.4f} nact={nact} "
                        f"({time.time() - t0:.0f}s)",
                        flush=True,
                    )
                    log.append({
                        "step": step, "ep": ep + 1,
                        "loss": round(float(loss), 4),
                        "ce": round(float(ce_m), 4),
                        "hinge": round(float(hi_m), 4),
                    })
                if cfg.max_steps and step >= cfg.max_steps:
                    done = True
                    break
        if cfg.max_steps and done:
            break
        torch.save(
            {n: p.detach().clone().cpu()
             for n, p in m.named_parameters() if p.requires_grad},
            os.path.join(out_dir, f"{cfg.cond}_lora_ep{ep + 1}.pt"),
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[E21@{seed}] ep{ep + 1}/{cfg.epochs} 完成 ({time.time() - t0:.0f}s)",
              flush=True)

    torch.save(
        {n: p.detach().clone().cpu()
         for n, p in m.named_parameters() if p.requires_grad},
        os.path.join(out_dir, f"{cfg.cond}_lora.pt"),
    )
    meta = {
        "exp": "E21_route_b_anchor",
        "anchor_mode": cfg.anchor_mode,
        "view": cfg.view,
        "ctx": cfg.ctx,
        "seed": seed,
        "epochs": cfg.epochs,
        "lr": cfg.lr,
        "margin_lambda": cfg.margin_lambda,
        "margin_gamma": cfg.margin_gamma,
        "data_dir": data_dir,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    print(f"[E21@{seed}] 训练完成 -> {out_dir}", flush=True)
    return m


# ---------------------------------------------------------------------------
# 零 GPU 自检

def selftest(anchor_mode: str = "abs"):
    """零 GPU 自检: 锚点真值往返 + 动作 token 定位 + 合成反向 + 训练/评测前缀对齐。"""
    import torch
    import torch.nn as nn
    from harpll.render_grid2d import grid_text
    from harpll.t1_value import load_tok
    from harpll.train_e18_soft import batch_loss, pad_batch

    tok = load_tok()
    sample_path = "data/ood_len3/samples.jsonl"
    if not os.path.exists(sample_path):
        sample_path = "data/e17_eval_orig/samples.jsonl"
    with open(sample_path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    t1 = [r for r in recs if r.get("family") == "T1" and not r["answer"].get("unreachable")][:20]
    for r in t1:
        if "nl_grid2d" not in r["views"]:
            r["views"]["nl_grid2d"] = grid_text(r["params"])

    with tempfile.TemporaryDirectory(prefix="e21st_") as tmp:
        with open(os.path.join(tmp, "samples.jsonl"), "w", encoding="utf-8") as f:
            for r in t1:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        split = t1[0]["split_role"]
        rows = build_rows_e21(tmp, tok, split, seed=1, view="nl_grid2d",
                              ctx=4096, anchor_mode=anchor_mode)

    # 1) 每步锚点真值与 parse_anchor 往返一致,且 gold 动作必在 anchor_argmin 内
    n_steps = 0
    for r in t1:
        env = T1Env(r["params"])
        s = env.init_state()
        for act in r["answer"]["actions"]:
            vals = anchor_values(env, s, mode=anchor_mode)
            txt = format_anchor(vals, mode=anchor_mode)
            parsed = parse_anchor(txt)
            assert parsed == vals, (r.get("sample_id"), vals, parsed)
            best = anchor_argmin(parsed, env.legal(s))
            assert act in best, (r.get("sample_id"), act, best, vals)
            s = env.step(s, act)
            n_steps += 1
    print(f"[selftest] 锚点真值 & argmin 往返通过 ({n_steps} 步, mode={anchor_mode})")

    # 2) 训练前缀与 step_prompt_prefix 逐 token 对齐
    r0 = t1[0]
    head, cpl, _ = full_train_text(r0, view="nl_grid2d", anchor_mode=anchor_mode)
    full_txt = head + cpl
    p1 = step_prompt_prefix(r0, [], view="nl_grid2d")
    assert full_txt.startswith(p1), "第 1 步前缀与训练文本不匹配"
    ids_full = tok(full_txt)["input_ids"]
    ids_p1 = tok(p1)["input_ids"]
    assert ids_full[:len(ids_p1)] == ids_p1, "第 1 步 token 前缀与训练序列不对齐"
    print(f"[selftest] 训练/评测第 1 步前缀逐 token 对齐 OK ({len(ids_p1)} tokens)")

    # 2b) 生成锚点 → 拼 " -> 动作: " 的评测前向前缀(token 口径)也要与训练一致
    env0 = T1Env(r0["params"])
    s0 = env0.init_state()
    acts0 = r0["answer"]["actions"]
    if acts0:
        vals0 = anchor_values(env0, s0, mode=anchor_mode)
        anc0 = format_anchor(vals0, mode=anchor_mode)
        # 训练动作位 hidden = "动作:" 的 ':' 之后(下一 token 才是 " R"),故评测 act_prompt
        # 必须止于 " -> 动作:"(不带尾空格;尾空格会在 Qwen 分词里多出 token 220 导致错位)
        act_p1 = p1 + " " + anc0 + ANCHOR_SEP.rstrip()
        assert full_txt.startswith(act_p1), "第 1 步 动作前缀与训练文本不匹配"
        ids_ap1 = tok(act_p1)["input_ids"]
        assert ids_full[:len(ids_ap1)] == ids_ap1, "第 1 步 动作前缀 token 不对齐"

        # 2c) 带模型自产锚点的第 2 步历史前缀逐 token 对齐
        s1 = env0.step(s0, acts0[0])
        p2 = step_prompt_prefix(
            r0, [(anc0, acts0[0], (s1[0], s1[1]))], view="nl_grid2d"
        )
        assert full_txt.startswith(p2), "第 2 步前缀与训练文本不匹配"
        ids_p2 = tok(p2)["input_ids"]
        assert ids_full[:len(ids_p2)] == ids_p2, "第 2 步 token 前缀与训练序列不对齐"
    print("[selftest] 训练/评测前缀逐 token 对齐 OK(1 步 / 动作位 / 2 步历史)")

    # 3) 合成前向/反向梯度检查
    torch.manual_seed(0)
    D = 8
    chunk = [{"seq": [1, 2, 3, 4, 5], "n_cpl": 3,
              "ann": {2: ((0,), (1, 2, 3), 0)}}]

    class Tok0:
        eos_token_id = 7

    ids, att, msk = pad_batch(chunk, Tok0())
    head_w = nn.Linear(D, 8)
    h = torch.randn(1, 5, D, requires_grad=True)
    aid_t = torch.tensor([0, 1, 2, 3])
    loss, ce_m, hi_m, nact = batch_loss(
        chunk, ids, att, msk, h, head_w, aid_t, 2.0, 0.5, use_soft=False
    )
    loss.backward()
    assert h.grad is not None and float(h.grad.norm()) > 0
    assert nact == 1
    print(f"[selftest] 合成前向/反向 OK: loss={float(loss):.4f} ce={float(ce_m):.4f} "
          f"hinge={float(hi_m):.4f}")
    print("[selftest] PASS")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mix_M50_d4_g2d")
    ap.add_argument("--out", default="out_e21/anchor")
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--view", default="nl_grid2d")
    ap.add_argument("--ctx", type=int, default=3072)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--anchor-mode", default="abs", choices=["abs", "delta"])
    ap.add_argument("--margin-gamma", type=float, default=2.0)
    ap.add_argument("--margin-lambda", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--audit-len", action="store_true")
    ap.add_argument(
        "--eval-dirs",
        default="data/e17_eval_orig,data/e17_eval_rot180,data/e17_eval_rotfliph",
    )
    cfg = ap.parse_args(argv)

    if cfg.selftest:
        selftest(anchor_mode=cfg.anchor_mode)
        return

    from harpll.t1_value import load_tok
    tok = load_tok()
    if cfg.audit_len:
        edirs = [x.strip() for x in cfg.eval_dirs.split(",") if x.strip()]
        audit_lengths(cfg.data, edirs, tok, view=cfg.view,
                      anchor_mode=cfg.anchor_mode, ctx=cfg.ctx)
        return

    import torch
    device = cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu"
    train_arm(cfg.seed, cfg.data, tok, cfg, device)


if __name__ == "__main__":
    main()
