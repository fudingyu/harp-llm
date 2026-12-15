# -*- coding: utf-8 -*-
"""几何分类器:给"唯一保距步"(forced step)打局部结构标签。

动机(docs/DEEP-BAND-DIAGNOSIS-2026-12-03.md §9.7):
  脱轨探针显示 forced 步正确率 0.7152,但错误高度不均匀:
    - 落点邻障碍>=2:仅 65 步(占 forced 步 6%),acc 0.3846,贡献 13% 错误
    - 开阔区 free>=3:726 步,acc 0.6653,贡献 81% 错误
    - 走廊 free==2:308 步,acc 0.8117
    - 死胡同 free==1:23 步,acc 1.000
  ⇒ 若按这几类做定向数据增广,必须先能**生成时**算出同一套标签。
  本模块是唯一的分类实现,derail_probe(评测)与 gen_geo(生成)共用。

标签定义(全部只看局部,不看 gold 路径):
  free      = 当前状态合法动作数(含来路方向)
  adj_obs   = 落点四邻中障碍/越界格的数目
  edge      = 落点是否在网格边界
  turn      = 落点之后的保距方向是否与本次动作不同(需 forward BFS)
  gate      = 本题是否含门;on_switch = 本状态是否在刷卡点上
"""
from __future__ import annotations

from collections import deque

DIRS = (("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1))
DMAP = {n: (dr, dc) for n, dr, dc in DIRS}
ACTIONS = tuple(n for n, _, _ in DIRS)


def _bfs(env, s):
    seen = {s: 0}
    q = deque([s])
    while q:
        cur = q.popleft()
        if env.is_goal(cur):
            return seen[cur]
        for a in env.legal(cur):
            ns = env.step(cur, a)
            if ns not in seen:
                seen[ns] = seen[cur] + 1
                q.append(ns)
    return None


def keep_actions(env, s):
    """该状态下"保距"动作集合 = 走完仍存在最短路。"""
    dcur = _bfs(env, s)
    if dcur is None:
        return []
    out = []
    for a in env.legal(s):
        d2 = _bfs(env, env.step(s, a))
        if d2 is not None and d2 == dcur - 1:
            out.append(a)
    return out


def classify(env, s, act):
    """给 (状态, 动作) 打几何标签。act 应是保距动作。"""
    r, c, hs = s
    dr, dc = DMAP[act]
    nr, nc = r + dr, c + dc
    free = len(env.legal(s))
    edge = int(nr in (0, env.h - 1) or nc in (0, env.w - 1))
    # 注意:这里**只数障碍、不数越界**,与 derail_probe._geo 完全一致。
    # 两者必须同定义,否则生成端筛出的"adj_obs>=2"与评测端统计的不是同一类。
    adj_obs = 0
    for a2 in ACTIONS:
        tr, tc = nr + DMAP[a2][0], nc + DMAP[a2][1]
        if (tr, tc) in env.obs:
            adj_obs += 1
    s2 = env.step(s, act)
    nhs = s2[2]
    nxt = keep_actions(env, s2)
    turn = int(bool(nxt) and act not in nxt)
    return {"free": free, "edge": edge, "adj_obs": adj_obs,
            "turn": turn, "gate": int(bool(env.gate)),
            "on_switch": int(bool(env.gate) and (r, c) == env.sw)}


def bucket_of(g):
    """把标签压成一个互斥的粗类,用于"按类配额"生成。优先级:越稀缺越先判。"""
    if g["adj_obs"] >= 2:
        return "adjobs2"
    if g["free"] >= 3:
        return "open"
    if g["free"] == 2:
        return "corridor"
    return "deadend"


def path_profile(env):
    """沿 gold 最短路走一遍,返回 (总步数, forced 步数, {类: 该类 forced 步数})。"""
    from .t1_path import canonical_path
    params = {"w": env.w, "h": env.h, "start": list(env.start),
              "goal": list(env.goal),
              "obstacles": sorted([list(o) for o in env.obs]),
              "gate": env.gate}
    acts, _ = canonical_path(params)
    if not acts:
        return None
    s = env.init_state()
    n_forced, cnt = 0, {}
    for a in acts:
        keep = keep_actions(env, s)
        if len(keep) == 1:
            n_forced += 1
            b = bucket_of(classify(env, s, keep[0]))
            cnt[b] = cnt.get(b, 0) + 1
        s = env.step(s, a)
    return {"n_steps": len(acts), "n_forced": n_forced, "by_class": cnt}
