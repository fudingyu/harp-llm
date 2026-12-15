# -*- coding: utf-8 -*-
"""2D ASCII 网格视角(E17 的输入表征)。

格式(2026-12-15,依 Hydrogen Q2 规格,两处偏离已注明):

    尺寸 24×24; 起点 S=(12,0), 终点 G=(17,14); 每步 U/D/L/R 移动一格, 不能出界或进 #。求最短序列。
    . . . . . . . . . . . . . . . . . . . . S . . .
    ...

关键工程点:**每格前加一个空格**(`" ."`, `" #"`, `" S"`, `" G"`, `" K"`, `" X"`),
使每格恰好是 1 个 token、每行 token 数严格等于宽度 ⇒ 列对齐。
实测(2026-12-15,Qwen3.5 tokenizer):不加空格时一行 token 数在 2–9 之间乱跳(BPE 会把 `....` 合并),
加空格后每行严格 = W,24×24 整图 599 token。

偏离 Hydrogen 规格的两处:
1. 门用 `X` 而不是 `D`、开关用 `K`。理由:动作字母是 U/D/L/R,格子用 `D` 会与"向下"动作同字。
2. 头部保留一行(尺寸/起点/终点,有门时加开关与门),不省略 —— 便于模型定位而不用在字符画里找坐标。
"""
from __future__ import annotations

import os
import re
import sys

WALL = "#"
FREE = "."
START = "S"
GOAL = "G"
SWITCH = "K"
GATE = "X"
GLYPHS = (FREE, WALL, START, GOAL, SWITCH, GATE)


def head_text(p):
    h = (f"尺寸 {p['w']}×{p['h']}; 起点 S=({p['start'][0]},{p['start'][1]}), "
         f"终点 G=({p['goal'][0]},{p['goal'][1]})")
    g = p.get("gate")
    if g:
        h += (f"; 开关 K=({g['switch'][0]},{g['switch'][1]}), "
              f"门 X=({g['gate_cell'][0]},{g['gate_cell'][1]}), 未到开关前不能进门")
    h += "; 每步 U/D/L/R 移动一格, 不能出界或进 #。求最短序列。"
    return h


def grid_text(p):
    """返回整段视角文本(头部 + 空行 + 网格)。"""
    h, w = p["h"], p["w"]
    obs = {tuple(o) for o in p["obstacles"]}
    rows = []
    for i in range(h):
        cells = []
        for j in range(w):
            ch = WALL if (i, j) in obs else FREE
            if (i, j) == tuple(p["start"]):
                ch = START
            if (i, j) == tuple(p["goal"]):
                ch = GOAL
            g = p.get("gate")
            if g:
                if (i, j) == tuple(g["switch"]):
                    ch = SWITCH
                if (i, j) == tuple(g["gate_cell"]):
                    ch = GATE
            cells.append(" " + ch)
        rows.append("".join(cells))
    return head_text(p) + "\n" + "\n".join(rows)


def parse_grid(text):
    """从视角文本反解出 params 的几何部分(用于往返校验)。"""
    lines = [l for l in text.split("\n") if l.strip()]
    head, rows = lines[0], lines[1:]
    glyph_rows = []
    for r in rows:
        toks = r.split()
        glyph_rows.append(toks)
    h = len(glyph_rows)
    w = len(glyph_rows[0]) if h else 0
    for i, r in enumerate(glyph_rows):
        if len(r) != w:
            raise ValueError(f"第 {i} 行宽度 {len(r)} != 首行宽度 {w}")
    obs, start, goal, sw, gc = set(), None, None, None, None
    for i in range(h):
        for j in range(w):
            ch = glyph_rows[i][j]
            if ch == WALL:
                obs.add((i, j))
            elif ch == START:
                start = (i, j)
            elif ch == GOAL:
                goal = (i, j)
            elif ch == SWITCH:
                sw = (i, j)
            elif ch == GATE:
                gc = (i, j)
            elif ch == FREE:
                pass
            else:
                raise ValueError(f"未知字符 {ch!r} @({i},{j})")
    # 若起点/终点与开关/门重合被 K/X 覆盖, 从 head 中回退解析坐标
    if start is None:
        ms = re.search(r"S=\((\d+),(\d+)\)", head)
        if ms:
            start = (int(ms.group(1)), int(ms.group(2)))
    if goal is None:
        mg = re.search(r"G=\((\d+),(\d+)\)", head)
        if mg:
            goal = (int(mg.group(1)), int(mg.group(2)))
    if start is None or goal is None:
        raise ValueError(f"网格与头部均缺少起点或终点: start={start}, goal={goal}")
    gate = None
    if sw or gc:
        gate = {"switch": list(sw) if sw else None, "gate_cell": list(gc) if gc else None}
    return {"w": w, "h": h, "obstacles": sorted(obs), "start": list(start),
            "goal": list(goal), "gate": gate}


def check_record(rec, tok=None, ctx=2048):
    """往返校验 + 每行等宽 + 总长。返回 (ok, 说明)。"""
    p = rec["params"]
    txt = grid_text(p)
    back = parse_grid(txt)
    same = (back["w"] == p["w"] and back["h"] == p["h"]
            and set(map(tuple, back["obstacles"])) == {tuple(o) for o in p["obstacles"]}
            and tuple(back["start"]) == tuple(p["start"])
            and tuple(back["goal"]) == tuple(p["goal"]))
    if p.get("gate"):
        g = p["gate"]
        same = same and back["gate"] and tuple(back["gate"]["switch"]) == tuple(g["switch"]) \
            and tuple(back["gate"]["gate_cell"]) == tuple(g["gate_cell"])
    msg = [f"往返一致 {same}"]
    ok = same
    if tok is not None:
        grid_rows = txt.split("\n")[1:]
        counts = [len(tok(r)["input_ids"]) for r in grid_rows]
        eq = len(set(counts)) == 1
        msg.append(f"每行 token 全等 {eq}(={counts[0] if counts else 0}, 宽度 {p['w']})")
        ok = ok and eq and counts and counts[0] == p["w"]
        n = len(tok(txt)["input_ids"])
        msg.append(f"视角 {n} token")
        if n >= ctx:
            msg.append(f"超上下文 {ctx}")
            ok = False
    return ok, "; ".join(msg)


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--no-tok", action="store_true")
    args = ap.parse_args()
    tok = None
    if not args.no_tok:
        from harpll.t1_value import load_tok
        tok = load_tok()
    path = os.path.join(args.data, "samples.jsonl") if os.path.isdir(args.data) else args.data
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    recs = [r for r in recs if r.get("family") == "T1"
            and (not args.split or r.get("split_role") == args.split)]
    if args.n:
        recs = recs[:args.n]
    bad = 0
    mx = 0
    for r in recs:
        ok, msg = check_record(r, tok)
        bad += (not ok)
        if tok:
            mx = max(mx, len(tok(grid_text(r["params"]))["input_ids"]))
        if not ok and bad <= 3:
            print(f"[bad] {r['sample_id']} {msg}")
    print(f"[grid2d] 题 {len(recs)} 失败 {bad} 最长视角 {mx} token")
    if recs:
        print("[样例]\n" + grid_text(recs[0]["params"]))
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
