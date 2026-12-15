"""T1 路径规划: 生成器 + oracle + 视角渲染。

params 规范化 schema（无表层命名）:
  w, h        网格尺寸
  start/goal  [row, col]
  obstacles   [[r, c], ...] 排序后存储
  gate        None 或 {"switch": [r,c], "gate_cell": [r,c]}
              语义: 未到过 switch 前不可进入 gate_cell

任务: 给出从 start 到 goal 的最短移动序列（U/D/L/R）。
oracle: 状态 BFS（含 has_switch 位）; verify 检查合法性与最优性。
"""
from __future__ import annotations

import json
import random
from collections import deque

from .structure import Structure

DIRS = (("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1))


# ---------- oracle ----------

def _bfs_all(params: dict):
    """全量状态 BFS。返回 (dist: {(r,c,hs): d}, parent: {(r,c,hs): (prev, action)})。"""
    w, h = params["w"], params["h"]
    obs = {tuple(o) for o in params["obstacles"]}
    gate = params["gate"]
    sr, sc = params["start"]
    hs0 = bool(gate) and (sr, sc) == tuple(gate["switch"])
    s0 = (sr, sc, hs0)
    dist = {s0: 0}
    parent: dict = {}
    q = deque([s0])
    while q:
        r, c, hs = q.popleft()
        for name, dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            if (nr, nc) in obs:
                continue
            if gate and (nr, nc) == tuple(gate["gate_cell"]) and not hs:
                continue
            nhs = hs or (bool(gate) and (nr, nc) == tuple(gate["switch"]))
            ns = (nr, nc, nhs)
            if ns not in dist:
                dist[ns] = dist[(r, c, hs)] + 1
                parent[ns] = ((r, c, hs), name)
                q.append(ns)
    return dist, parent


def bfs_dist(params: dict):
    dist, _ = _bfs_all(params)
    cand = [d for (r, c, _), d in dist.items() if (r, c) == tuple(params["goal"])]
    return min(cand) if cand else None


def canonical_path(params: dict):
    """确定性最短路（BFS 固定方向序）。返回 (actions, cells)，不可达返回 (None, None)。"""
    dist, parent = _bfs_all(params)
    goal = tuple(params["goal"])
    cand = [(d, s) for s, d in dist.items() if (s[0], s[1]) == goal]
    if not cand:
        return None, None
    _, s = min(cand, key=lambda x: (x[0], x[1]))
    actions: list = []
    cells = [(s[0], s[1])]
    while s in parent:
        prev, name = parent[s]
        actions.append(name)
        cells.append((prev[0], prev[1]))
        s = prev
    actions.reverse()
    cells.reverse()
    return actions, cells


def verify(params: dict, actions: list) -> dict:
    """候选答案 = 动作序列。返回 {ok, reason, steps, optimal?}。"""
    w, h = params["w"], params["h"]
    obs = {tuple(o) for o in params["obstacles"]}
    gate = params["gate"]
    r, c = params["start"]
    hs = bool(gate) and (r, c) == tuple(gate["switch"])
    dmap = {name: (dr, dc) for name, dr, dc in DIRS}
    for step, a in enumerate(actions):
        if a not in dmap:
            return {"ok": False, "reason": "bad_action", "steps": step}
        dr, dc = dmap[a]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < h and 0 <= nc < w):
            return {"ok": False, "reason": "out_of_bounds", "steps": step}
        if (nr, nc) in obs:
            return {"ok": False, "reason": "obstacle", "steps": step}
        if gate and (nr, nc) == tuple(gate["gate_cell"]) and not hs:
            return {"ok": False, "reason": "gate_locked", "steps": step}
        hs = hs or (bool(gate) and (nr, nc) == tuple(gate["switch"]))
        r, c = nr, nc
    ok = (r, c) == tuple(params["goal"])
    out = {"ok": ok, "reason": "ok" if ok else "not_goal", "steps": len(actions)}
    if ok:
        out["optimal"] = (bfs_dist(params) == len(actions))
    return out


# ---------- 生成 ----------

def _free_cells(w, h, blocked):
    return [(r, c) for r in range(h) for c in range(w) if (r, c) not in blocked]


def _mk(w, h, start, goal, obs, gate=None):
    return {"w": w, "h": h, "start": list(start), "goal": list(goal),
            "obstacles": sorted([list(o) for o in obs]), "gate": gate}


def _accept(params, bucket):
    d = bfs_dist(params)
    if d is None:
        return None
    lo, hi = bucket["path_len"]
    return d if lo <= d <= hi else None


def _accept_detour(params, bucket):
    """绕行验收: dist - 曼哈顿 ∈ bucket["detour"] → 障碍必然改变最短路（非装饰）。
    若 bucket 同时给 path_len（v7 长路径桶），绝对长度也必须在窗口内。"""
    d = bfs_dist(params)
    if d is None:
        return None
    man = (abs(params["goal"][0] - params["start"][0])
           + abs(params["goal"][1] - params["start"][1]))
    det = d - man
    lo, hi = bucket["detour"]
    if not (lo <= det <= hi):
        return None
    if "path_len" in bucket:
        lo, hi = bucket["path_len"]
        if not (lo <= d <= hi):
            return None
    return d


def _gen_corridor(rng, bucket):
    start = (0, 0)
    for _ in range(400):
        w = rng.randint(*bucket["grid"]); h = rng.randint(*bucket["grid"])
        # 目标放网格内部: 角到角时"可达⇒最短=曼哈顿"是定理（任意 4-连通路径
        # 必须跨过每条反对角线）, 绕行只在非对角目标上可能。
        gr = rng.randint(1, h - 2); gc = rng.randint(1, w - 2)
        goal = (gr, gc)
        if not (bucket["goal_man"][0] <= gr + gc <= bucket["goal_man"][1]):
            continue
        # 构造式强制绕行: 封锁矩形内目标的全部有向入口
        # （目标前 1-3 条反对角线段, 段长 2/5/9 格）→ 进入目标必从矩形外绕入
        # kmax 可被 bucket 覆盖(ood_len3 41-50 用更深封锁;缺省=历史行为不变)
        kmax = int(bucket.get("kmax") or (
            3 if bucket["detour"][1] >= 8 else
            (2 if bucket["detour"][1] >= 5 else 1)))
        k_block = rng.randint(1, kmax)
        S = gr + gc
        blocked = set()
        for s in range(S - 1, S - 1 - k_block, -1):
            for r in range(max(0, s - gc), min(gr, s) + 1):
                cell = (r, s - r)
                if cell not in (start, goal):
                    blocked.add(cell)
        n_obs = rng.randint(*bucket["n_obs"])
        if len(blocked) > n_obs:
            continue
        obs = set(blocked)
        all_cells = _free_cells(w, h, {start, goal})
        outside = [c for c in all_cells if c not in obs]
        rest = min(n_obs - len(blocked), len(outside))
        if rest > 0:
            obs |= set(rng.sample(outside, rest))
        params = _mk(w, h, start, goal, obs)
        d = _accept_detour(params, bucket)
        if d is not None:
            return params, d
    raise RuntimeError("corridor 生成失败")


def _gen_rooms(rng, bucket):
    """返回 (params, dist, gap_cells)。墙 = 障碍线 + 豁口。

    双模式: bucket 含 detour → 内部目标 + 绕行验收;
            bucket 含 path_len → 角目标 + 绝对窗口（keydoor 内部调用用）。
    """
    use_detour = "detour" in bucket
    start = (0, 0)
    for _ in range(400):
        w = rng.randint(*bucket["grid"]); h = rng.randint(*bucket["grid"])
        if use_detour:
            gr = rng.randint(1, h - 2); gc = rng.randint(1, w - 2)
            goal = (gr, gc)
            if not (bucket["goal_man"][0] <= gr + gc <= bucket["goal_man"][1]):
                continue
        else:
            goal = (h - 1, w - 1)
        obs: set = set()
        gaps: list = []
        for _ in range(rng.randint(1, 2)):
            if rng.random() < 0.5:
                wx = rng.randint(1, w - 2)
                gs = rng.sample(range(h), rng.randint(1, 2))
                obs |= {(r, wx) for r in range(h) if r not in gs}
                gaps += [(g, wx) for g in gs]
            else:
                wy = rng.randint(1, h - 2)
                gs = rng.sample(range(w), rng.randint(1, 2))
                obs |= {(wy, c) for c in range(w) if c not in gs}
                gaps += [(wy, g) for g in gs]
        obs -= {start, goal}
        extra = rng.randint(bucket["n_obs"][0], bucket["n_obs"][1])
        free = _free_cells(w, h, obs | {start, goal})
        obs |= set(rng.sample(free, min(extra, len(free))))
        if use_detour:
            # 构造式强制绕行（同 corridor）: 封锁矩形内目标的全部有向入口
            S = gr + gc
            kmax = int(bucket.get("kmax") or (
                3 if bucket["detour"][1] >= 8
                else 2 if bucket["detour"][1] >= 5 else 1))
            k_block = rng.randint(1, kmax)
            for s in range(S - 1, S - 1 - k_block, -1):
                for r in range(max(0, s - gc), min(gr, s) + 1):
                    cell = (r, s - r)
                    if cell not in (start, goal):
                        obs.add(cell)
            params = _mk(w, h, start, goal, obs)
            d = _accept_detour(params, bucket)
        else:
            params = _mk(w, h, start, goal, obs)
            d = _accept(params, bucket)
        if d is not None:
            return params, d, gaps
    raise RuntimeError("rooms 生成失败")


def _gate_on(w, h, obs, start, goal, gc, bucket):
    """尝试把 gc 设为割点门。成功返回 (gate, dist, params)。"""
    locked = _mk(w, h, start, goal, obs | {gc})
    if bfs_dist(locked) is not None:
        return None  # 锁死仍可达 → 非割点
    side = [c for c in _free_cells(w, h, obs | {start, goal, gc})
            if bfs_dist(_mk(w, h, start, c, obs | {gc})) is not None]
    if not side:
        return None
    sw = side[0]
    gate = {"switch": list(sw), "gate_cell": list(gc)}
    cand = _mk(w, h, start, goal, obs, gate)
    d = _accept(cand, bucket)
    if d is not None:
        return gate, d, cand
    return None


def _gen_gate(rng, bucket, rooms=False):
    if rooms:
        for _ in range(80):
            params, _, gaps = _gen_rooms(
                rng, {"grid": bucket["grid"], "path_len": [2, 99],
                      "n_obs": bucket["n_obs"]})
            w, h = params["w"], params["h"]
            start = tuple(params["start"]); goal = tuple(params["goal"])
            obs = {tuple(o) for o in params["obstacles"]}
            cands = [g for g in gaps if g not in (start, goal)]
            rng.shuffle(cands)
            for gc in cands:
                res = _gate_on(w, h, obs, start, goal, gc, bucket)
                if res:
                    return res[2], res[1]
        raise RuntimeError("keydoor 生成失败")
    # 构造式: 对角墙 r+c=g (8-连通, 锚定上/左边界) 围住起点口袋;
    # 4-连通自由格跨越 r+c=g 必经过链上格 → 门=链上任一格, 锁门即割断。
    for _ in range(120):
        w = rng.randint(*bucket["grid"]); h = rng.randint(*bucket["grid"])
        goal = (h - 1, w - 1)
        gmax = min(4, min(h, w) - 2)
        if gmax < 2:
            continue
        g = rng.randint(2, gmax)
        chain = [(r, g - r) for r in range(g + 1)]
        gate_cell = chain[rng.randrange(len(chain))]
        obstacles = set(chain) - {gate_cell}
        pocket = [(r, c) for r in range(h) for c in range(w)
                  if r + c < g and (r, c) not in obstacles]
        sw_cands = [c for c in pocket if c not in ((0, 0), goal, gate_cell)]
        if not sw_cands:
            continue
        sw = rng.choice(sw_cands)
        # 额外障碍只放链外, 且不动门外侧两邻格(保证开门后有出路)
        guard = {(gate_cell[0] + 1, gate_cell[1]),
                 (gate_cell[0], gate_cell[1] + 1)}
        free = [(r, c) for r in range(h) for c in range(w)
                if r + c > g and (r, c) not in obstacles
                and (r, c) not in guard and (r, c) != goal]
        extra = rng.randint(bucket["n_obs"][0], min(bucket["n_obs"][1], len(free)))
        if extra:
            obstacles |= set(rng.sample(free, extra))
        gate = {"switch": list(sw), "gate_cell": list(gate_cell)}
        params = _mk(w, h, (0, 0), goal, obstacles, gate)
        d = _accept(params, bucket)
        if d is not None:
            return params, d
    raise RuntimeError("gate 生成失败")


def gen(template_id: str, rng: random.Random, bucket: dict) -> dict:
    if template_id == "T1-corridor-01":
        params, d = _gen_corridor(rng, bucket)
    elif template_id == "T1-rooms-01":
        params, d, _ = _gen_rooms(rng, bucket)
    elif template_id == "T1-gate-01":
        params, d = _gen_gate(rng, bucket, rooms=False)
    elif template_id == "T1-keydoor-01":
        params, d = _gen_gate(rng, bucket, rooms=True)
    else:
        raise KeyError(template_id)
    out = recompute(params)
    out["complexity"]["path_len"] = d
    return out


def recompute(params: dict) -> dict:
    """gold 重算（生成与反事实共用入口）。"""
    d = bfs_dist(params)
    man = (abs(params["goal"][0] - params["start"][0])
           + abs(params["goal"][1] - params["start"][1]))
    if d is None:
        answer = {"unreachable": True}
        trajectory = None
        z3 = ["unreachable"]
    else:
        actions, cells = canonical_path(params)
        answer = {"actions": actions, "optimal_len": d}
        trajectory = {"cells": [list(c) for c in cells], "actions": actions}
        z3 = ["route_shortest"]
    gate = params["gate"]
    z1 = {"start": params["start"], "goal": params["goal"],
          "n_obstacles": len(params["obstacles"])}
    z2 = ["bounds", "obstacles"]
    if gate:
        z2.append("gate_locked_until_switch")
        z3.append("switch_before_gate")
    complexity = {"grid_w": params["w"], "grid_h": params["h"], "path_len": d,
                  "detour": (d - man) if d is not None else None,
                  "n_obstacles": len(params["obstacles"])}
    return {"params": params, "answer": answer, "trajectory": trajectory,
            "z": {"Z1": z1, "Z2": z2, "Z3": z3}, "complexity": complexity}


# ---------- 视角渲染 ----------

def _cells_zh(cells):
    return "、".join(f"({r},{c})" for r, c in cells) if cells else "无"


def render_views(struct: Structure, style: str) -> dict:
    p = struct.params
    gate = p["gate"]
    obs = [tuple(o) for o in p["obstacles"]]

    if style == "plain":
        nl = (f"机器人在 {p['w']}×{p['h']} 网格的位置 ({p['start'][0]},{p['start'][1]})，"
              f"要去 ({p['goal'][0]},{p['goal'][1]})。障碍格：{_cells_zh(obs)}。")
        if gate:
            nl += (f"格 ({gate['gate_cell'][0]},{gate['gate_cell'][1]}) 是锁着的门，"
                   f"必须先经过开关格 ({gate['switch'][0]},{gate['switch'][1]}) 才能进门。")
        nl += ("每步可 上(U)/下(D)/左(L)/右(R) 移动一格，不能出界或进障碍格。"
               "请给出最短移动序列（如 RRDLLU）。")
    elif style == "alt_formal":
        nl = (f"Grid G=[{p['w']}×{p['h']}]; s0={tuple(p['start'])}; "
              f"s*={tuple(p['goal'])}; O={_cells_zh(obs)}。")
        if gate:
            nl += (f" g={tuple(gate['gate_cell'])} 需 visited({tuple(gate['switch'])}) "
                   f"方可进入。")
        nl += " 动作集 A={U,D,L,R}; 求 argmin|path|, s.t. 路径合法。"
    elif style == "alt_story":
        nl = (f"一座 {p['h']} 行 {p['w']} 列的迷宫仓库，叉车停在 "
              f"({p['start'][0]},{p['start'][1]}) 号货位，要开到 "
              f"({p['goal'][0]},{p['goal'][1]}) 号货位。")
        if obs:
            nl += f"这些货位堆满货物进不去：{_cells_zh(obs)}。"
        if gate:
            nl += (f"({gate['gate_cell'][0]},{gate['gate_cell'][1]}) 号位有道闸门，"
                   f"得先绕到 ({gate['switch'][0]},{gate['switch'][1]}) 号位的控制台刷卡。")
        nl += "叉车每秒挪一格（上下左右），请规划最短路线并用 UDLR 表示。"
    else:
        raise ValueError(f"未注册风格: {style}")

    js = json.dumps({"template_id": struct.template_id, "params": p},
                    ensure_ascii=False, sort_keys=True)

    math = (f"W={p['w']}; H={p['h']}; s0={tuple(p['start'])}; s*={tuple(p['goal'])}; "
            f"O={_cells_zh(obs)}; A={{U,D,L,R}}")
    if gate:
        math += (f"; enter({tuple(gate['gate_cell'])}) => "
                 f"visited({tuple(gate['switch'])})")
    math += "; 求 min Σ_t"

    code_lines = [f"W, H = {p['w']}, {p['h']}",
                  f"START = ({p['start'][0]}, {p['start'][1]})",
                  f"GOAL = ({p['goal'][0]}, {p['goal'][1]})",
                  f"OBSTACLES = {sorted(obs)!r}"]
    if gate:
        code_lines.append(f"SWITCH = ({gate['switch'][0]}, {gate['switch'][1]})")
        code_lines.append(f"GATE = ({gate['gate_cell'][0]}, {gate['gate_cell'][1]})  "
                          f"# 未到 SWITCH 前不可进入")
    code_lines.append("# 每步 U/D/L/R 移动一格, 不出界/不进障碍; 求 START→GOAL 最短序列")
    code = "\n".join(code_lines)

    return {"nl": nl, "json": js, "math": math, "code": code}


def to_structure(template_id: str, params: dict, complexity: dict) -> Structure:
    return Structure("T1", template_id, params, complexity)
