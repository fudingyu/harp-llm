# -*- coding: utf-8 -*-
"""C 轮:MLM-U 多步前瞻目标的数据构造(文献 2412.05117)。

与基线(cot,fmt="cot")的**唯一差别**:每条步骤行在"当前动作"之后、状态位置之前
插入未来 k 步动作作为辅助监督:

    基线:  第t步: R, 走后位置=(2,3)
    MLM-U: 第t步: R, 之后: R U R, 走后位置=(2,3)

为什么这样切:
- 动作 token 的紧邻前缀仍是 "第t步: ",与评测端解析口径一致;
- "之后: ..." 迫使位置 "第t步: " 的隐状态编码"未来 k 步行进计划",
  这正是文献里多步预测优于 next-token 的机制;
- **历史一律用标准格式(无前瞻)**,因此推理端不需要改 `state_text`/`eval_greedy`:
  模型自己发出的前瞻片段在执行时丢弃即可,喂回去的历史仍是标准行。

行构造:对每条 gold 最短路,取起点与 25/50/75% 截断点作为"当前步 t",
历史 1..t-1 为标准行,完成区 t..L 为前瞻行(截断点之前的题目等价于一个更短的
合法问题:后缀 of shortest path 仍是 shortest path)。
"""
from __future__ import annotations

import json
import os

import numpy as np

from .o1_cot import (ANS_MARK, CTX, STEPS_MARK, VIEWS)
from . import pilot as cpu_pilot

K_DEFAULT = 3
CUTS = (0.0, 0.25, 0.5, 0.75)
DMAP = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def path_positions(rec):
    acts = rec["answer"]["actions"]
    r, c = rec["params"]["start"]
    pos = []
    for a in acts:
        dr, dc = DMAP[a]
        r, c = r + dr, c + dc
        pos.append((r, c))
    return acts, pos


def plain_line(acts, pos, t):
    return f"第{t}步: {acts[t - 1]}, 走后位置=({pos[t - 1][0]},{pos[t - 1][1]})"


def ahead_line(acts, pos, t, k=K_DEFAULT):
    nxt = acts[t:t + k]
    tail = f", 之后: {' '.join(nxt)}" if nxt else ""
    return (f"第{t}步: {acts[t - 1]}{tail}, "
            f"走后位置=({pos[t - 1][0]},{pos[t - 1][1]})")


def row_for(rec, tok, t0, view, k=K_DEFAULT):
    """生成一条 (seq, n_cpl, view, rec);t0 为 1-based 当前步。"""
    acts, pos = path_positions(rec)
    L = len(acts)
    if not (1 <= t0 <= L):
        return None
    head = rec["views"][view] + STEPS_MARK
    head += "".join(plain_line(acts, pos, i) + "\n" for i in range(1, t0))
    head += f"第{t0}步: "
    mid = ahead_line(acts, pos, t0, k).split(": ", 1)[1] + "\n"
    mid += "".join(ahead_line(acts, pos, i, k) + "\n"
                   for i in range(t0 + 1, L + 1))
    ans = ",".join(acts[t0 - 1:])          # 截断后的答案 = 剩余动作
    text = head + mid + ANS_MARK + ans
    ids = tok(text)["input_ids"] + [tok.eos_token_id]
    n_cpl = len(ids) - len(tok(head)["input_ids"])
    seq = ids[-CTX:]
    n_cpl = min(n_cpl, len(seq) - 2)
    if n_cpl < 2:
        return None
    return (seq, n_cpl, view, rec)


def build_rows_mlmu(data_dir, tok, split_role, k=K_DEFAULT, seed=0,
                    cuts=None, families=("T1",)):
    """cuts=None → (0.0,):每条 gold 轨迹只从起点出发。

    `data/bsft2` 这类数据**已经**含 25/50/75% 截断行(每源题 4 条),
    若这里再截断会 4× 膨胀且与基线行数不可比;对未截断的数据集
    (如 pilot_v8)可显式传 cuts=CUTS。"""
    if cuts is None:
        cuts = (0.0,)
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs
            if r["split_role"] == split_role and r["family"] in families
            and not r["answer"].get("unreachable")
            and r["answer"].get("actions")]
    rng = np.random.default_rng(seed)
    rows = []
    for r in pool:
        acts, _ = path_positions(r)
        L = len(acts)
        view = str(rng.choice(VIEWS))
        for cut in cuts:
            t0 = 1 + int(round(cut * (L - 1)))
            row = row_for(r, tok, t0, view, k)
            if row is not None:
                rows.append(row)
    return rows
