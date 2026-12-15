# -*- coding: utf-8 -*-
"""D4 几何增广:对 T1 语料做 8 个二面体变换(恒等/三旋转/四镜像),
动作与题面同步重写,并在写出前用 BFS 逐条验证"仍是合法且最优"。

动机(见 docs/LIT-REVIEW-2026-12-14.md):
  - 模型的致命错误是**方向先验**(打平处总选 D),这正是"方向敏感启发式";
  - 答案由 BFS 按固定 U,D,L,R 顺序生成 ⇒ 多解岔口 94–99.9% 取 D,标签本身带方向伪影;
  - D4 增广在保持任务语义的同时打散方向统计,是唯一"改方向先验但不改题目难度"的干预。

用法:
  python -m harpll.gen_d4_aug --src data/pilot_v8 --out data/pilot_v8_d4 --per 8
  --per 1:每条原题随机取一个变换(语料规模不变,训练算力不变)
  --per 8:每条原题出全部 8 个变换
输出目录与输入同结构(samples.jsonl),sample_id 加 `_d4<k>` 后缀。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll.t1_path import render_views, to_structure
from harpll.t1_value import T1Env

ACT = ("U", "D", "L", "R")
STYLES = ("plain", "alt_formal", "alt_story")

# (名字, 坐标映射, 动作映射);坐标映射以 (r,c,h,w) 为输入
TRANSFORMS = [
    ("id",   lambda r, c, h, w: (r, c),               dict(U="U", D="D", L="L", R="R")),
    ("r90",  lambda r, c, h, w: (c, h - 1 - r),       dict(U="R", R="D", D="L", L="U")),
    ("r180", lambda r, c, h, w: (h - 1 - r, w - 1 - c), dict(U="D", D="U", L="R", R="L")),
    ("r270", lambda r, c, h, w: (w - 1 - c, r),       dict(U="L", L="D", D="R", R="U")),
    ("flipv", lambda r, c, h, w: (r, w - 1 - c),      dict(U="U", D="D", L="R", R="L")),
    ("fliph", lambda r, c, h, w: (h - 1 - r, c),      dict(U="D", D="U", L="L", R="R")),
    ("trans", lambda r, c, h, w: (c, r),              dict(U="L", L="U", D="R", R="D")),
    ("atrans", lambda r, c, h, w: (h - 1 - c, w - 1 - r), dict(U="R", R="U", D="L", L="D")),
]


# 不交换行列的 4 个(非方阵也能用)
NON_SWAP = ["id", "r180", "flipv", "fliph"]


def detect_style(rec):
    for st in STYLES:
        if render_views(to_structure(rec.get("template_id", ""), rec["params"],
                                     rec.get("complexity", {})), st)["nl"] == rec["views"]["nl"]:
            return st
    return None


def transform(rec, name, fmap, amap, style):
    p = dict(rec["params"])
    h, w = p["h"], p["w"]
    # 旋转 90/270 或转置会交换行列数
    swap = name in ("r90", "r270", "trans", "atrans")
    if swap and h != w:
        return None, f"{name}: 非方阵({h}x{w})不能做交换行列的变换"
    nh, nw = (w, h) if swap else (h, w)

    def mv(rc):
        r, c = fmap(rc[0], rc[1], h, w)
        return [r, c]

    p["start"] = mv(p["start"])
    p["goal"] = mv(p["goal"])
    p["obstacles"] = [mv(o) for o in p["obstacles"]]
    p["h"], p["w"] = nh, nw
    if p.get("gate"):
        g = dict(p["gate"])
        g["gate_cell"] = mv(g["gate_cell"])
        g["switch"] = mv(g["switch"])
        p["gate"] = g

    actions = [amap[a] for a in rec["answer"]["actions"]]
    comp = dict(rec.get("complexity", {}))
    comp["grid_w"], comp["grid_h"] = nw, nh

    env = T1Env(p)
    s = env.init_state()
    for a in actions:
        if a not in env.legal(s):
            return None, f"{name}: 动作非法 {a}"
        s = env.step(s, a)
    if not env.is_goal(s):
        return None, f"{name}: 走不到终点"
    d = env.bfs(env.init_state())
    if d != len(actions):
        return None, f"{name}: 非最优 {d} vs {len(actions)}"

    new = json.loads(json.dumps(rec))
    new["params"] = p
    new["complexity"] = comp
    new["answer"] = dict(rec["answer"])
    new["answer"]["actions"] = actions
    new["trajectory"] = {"cells": [[s[0], s[1]] for s in
                                   _cells(p, actions)], "actions": actions}
    # 必须保留全部四种视角:build_rows 会按 VIEWS 随机取 json/math/code,
    # 只写 nl 会在训练时 KeyError('math')(2026-12-15 实际踩到)
    new["views"] = render_views(to_structure(rec.get("template_id", ""), p, comp), style)
    new["sample_id"] = f"{rec['sample_id']}_d4{name}"
    new["d4"] = {"src": rec["sample_id"], "tf": name}
    return new, None


def _cells(p, actions):
    env = T1Env(p)
    s = env.init_state()
    out = [s]
    for a in actions:
        s = env.step(s, a)
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=1, help="每条原题输出的变换数(1..8)")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--keep-orig", action="store_true", help="是否同时保留原题")
    ap.add_argument("--no-id", action="store_true",
                    help="不抽恒等变换(默认抽;不抽会把右下象限饿死到 5%)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    recs = [json.loads(l) for l in open(os.path.join(args.src, "samples.jsonl"), encoding="utf-8")]
    os.makedirs(args.out, exist_ok=True)
    out, skipped, styles = [], 0, {}
    for rec in recs:
        # 只增广训练角色的 T1 题;验证/评测角色与其他题族原样输出
        if rec.get("family") != "T1" or rec.get("split_role") != "train":
            out.append(rec); continue
        style = detect_style(rec)
        styles[style] = styles.get(style, 0) + 1
        if style is None:
            out.append(rec); skipped += 1; continue
        if args.keep_orig:
            out.append(rec)
        if args.per >= 8:
            picks = TRANSFORMS
        else:
            # 非方阵:Klein 四元群 {id, r180, flipv, fliph} ⇒ 终点四象限各 ~25%
            # 方阵:全部 8 个变换 ⇒ 四象限各 ~25%,且交换行列的变换能补横向首步
            square = (rec["params"]["h"] == rec["params"]["w"])
            names = NON_SWAP if not square else [n for n, _, _ in TRANSFORMS]
            if args.no_id:
                names = [n for n in names if n != "id"]
            k = max(1, args.per)
            off = len(out)
            picks = [(n, f, a) for n, f, a in TRANSFORMS
                     if n in {names[(off + i) % len(names)] for i in range(k)}]
        for name, fmap, amap in picks:
            new, err = transform(rec, name, fmap, amap, style)
            if err:
                skipped += 1
                if skipped <= 5:
                    print(f"[d4] skip {rec['sample_id']} {err}")
                continue
            if err:
                if skipped <= 5:
                    print(f"[d4] skip {rec['sample_id']} {err}")
                skipped += 1
                continue
            out.append(new)

    with open(os.path.join(args.out, "samples.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[d4] 输入 {len(recs)} 输出 {len(out)} 跳过 {skipped} 风格 {styles}")
    print(f"[d4] -> {args.out}/samples.jsonl")


if __name__ == "__main__":
    main()
