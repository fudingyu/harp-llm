"""T2 资源转移: 生成器 + oracle + 视角渲染。

params 规范化 schema:
  n          容器数（位置化 id: c0..c{n-1}）
  init       初始量列表
  caps       容量列表
  edges      [[i, j], ...] 允许的转移方向（有向）
  rules      [] 或 [{"type": "threshold", "cont": i, "k": k},
                    {"type": "after_event", "cont": j}]
             threshold: 从 cont 转出前, 当前量须 >= k
             after_event: cont 接收过至少一次转移后才允许转出
  goal       目标量列表
  max_steps  步数上限

任务: 给出操作序列 [[src, dst, amt], ...]，合法执行后达到 goal。
多解 → verifier 判定（规范 §2: 不做唯一文本 exact match）。
oracle: 状态空间 BFS（量, 是否接收过）给 min_steps 供审计/参考。
"""
from __future__ import annotations

import json
import random
from collections import deque

from .structure import Structure


# ---------- oracle ----------

def _rules_ok(amounts, received, rules, src) -> bool:
    for r in rules:
        if r["type"] == "threshold" and r["cont"] == src and amounts[src] < r["k"]:
            return False
        if r["type"] == "after_event" and r["cont"] == src and not received[src]:
            return False
    return True


def _legal_ops(amounts, received, caps, edges, rules):
    ops = []
    for i, j in edges:
        hi = min(amounts[i], caps[j] - amounts[j])
        if hi >= 1 and _rules_ok(amounts, received, rules, i):
            for amt in range(1, hi + 1):
                ops.append((i, j, amt))
    return ops


def _bfs_all(params: dict):
    """状态 BFS（到达 goal 即早停）。返回 (dist, parent)。状态 = (量元组, 接收过元组)。"""
    n = params["n"]
    caps = params["caps"]; edges = [tuple(e) for e in params["edges"]]
    rules = params["rules"]
    goal = tuple(params["goal"])
    s0 = (tuple(params["init"]), (False,) * n)
    dist = {s0: 0}
    parent: dict = {}
    q = deque([s0])
    while q:
        state = (amounts, received) = q.popleft()
        if amounts == goal:
            break  # 首个出队的 goal 状态即最短
        for i, j, amt in _legal_ops(amounts, received, caps, edges, rules):
            na = list(amounts); na[i] -= amt; na[j] += amt
            nr = list(received); nr[j] = True
            ns = (tuple(na), tuple(nr))
            if ns not in dist:
                dist[ns] = dist[(amounts, received)] + 1
                parent[ns] = ((amounts, received), (i, j, amt))
                q.append(ns)
    return dist, parent


def bfs_min_steps(params: dict):
    """从 init 到 goal 的最少步数; 不可达返回 None。"""
    dist, _ = _bfs_all(params)
    goal = tuple(params["goal"])
    cand = [d for (a, _), d in dist.items() if a == goal]
    return min(cand) if cand else None


def canonical_plan(params: dict):
    """确定性最少步计划（最短目标状态中取键序最小者）。不可达返回 None。"""
    dist, parent = _bfs_all(params)
    goal = tuple(params["goal"])
    cand = [(d, s) for s, d in dist.items() if s[0] == goal]
    if not cand:
        return None
    _, s = min(cand)
    ops: list = []
    while s in parent:
        prev, op = parent[s]
        ops.append(list(op))
        s = prev
    ops.reverse()
    return ops


def verify(params: dict, ops: list) -> dict:
    """候选答案 = 操作序列 [[src,dst,amt],...]。verifier 判定（多解合法）。"""
    amounts = list(params["init"])
    caps = params["caps"]
    edges = {tuple(e) for e in params["edges"]}
    rules = params["rules"]
    received = [False] * params["n"]
    for step, op in enumerate(ops):
        if not (isinstance(op, (list, tuple)) and len(op) == 3):
            return {"ok": False, "reason": "bad_op", "steps": step}
        i, j, amt = op
        if (i, j) not in edges:
            return {"ok": False, "reason": "bad_edge", "steps": step}
        if not isinstance(amt, int) or amt <= 0:
            return {"ok": False, "reason": "bad_amount", "steps": step}
        if amounts[i] < amt:
            return {"ok": False, "reason": "insufficient", "steps": step}
        if amounts[j] + amt > caps[j]:
            return {"ok": False, "reason": "cap_exceeded", "steps": step}
        if not _rules_ok(amounts, received, rules, i):
            return {"ok": False, "reason": "rule_violation", "steps": step}
        amounts[i] -= amt
        amounts[j] += amt
        received[j] = True
    if len(ops) > params["max_steps"]:
        return {"ok": False, "reason": "too_many_steps", "steps": len(ops)}
    ok = amounts == list(params["goal"])
    return {"ok": ok, "reason": "ok" if ok else "goal_mismatch",
            "steps": len(ops), "final": amounts}


# ---------- 生成 ----------

def _try_gen(template_id, rng, bucket):
    n = rng.randint(*bucket["n"])
    target_len = rng.randint(*bucket["ref_len"])
    # 质量守恒: 总质量 ≥ 目标步数, 否则游走提前枯竭（长度 OOD 失真的根因）
    caps = [rng.randint(*bucket["cap"]) for _ in range(n)]
    if sum(caps) < target_len + n:
        caps = [c + (target_len + n) // n for c in caps]
    init = [rng.randint(0, c) for c in caps]
    guard = 0
    while sum(init) < target_len and guard < 400:
        k = rng.randrange(n)
        if init[k] < caps[k]:
            init[k] += 1
        guard += 1
    if sum(init) < target_len:
        return None
    edges = [[i, i + 1] for i in range(n - 1)]

    rules: list = []
    rule_tags: list = []
    if template_id == "T2-rule-threshold-01":
        t = rng.randint(1, n - 2)
        if init[t - 1] < 1 or init[t] >= caps[t]:
            return None
        # 绑定式构造: k > init[t] → 必须先补足才能转出（规则真正改变最优行为）
        k = rng.randint(init[t] + 1, min(caps[t], init[t] + init[t - 1]))
        rules = [{"type": "threshold", "cont": t, "k": k}]
        rule_tags = ["respect_threshold"]
    elif template_id == "T2-rule-order-01":
        t = rng.randint(1, n - 2)
        if init[t] < 1:
            return None  # 有初始量才存在"提前转出"的诱惑, 规则才有约束力
        rules = [{"type": "after_event", "cont": t}]
        rule_tags = ["receive_before_send"]
    elif template_id == "T2-condchain-01":
        if n < 4 or init[0] < 1 or init[1] >= caps[1] or init[n - 2] < 1:
            return None
        k = rng.randint(init[1] + 1, min(caps[1], init[1] + init[0]))
        rules = [{"type": "threshold", "cont": 1, "k": k},
                 {"type": "after_event", "cont": n - 2}]
        rule_tags = ["respect_threshold", "receive_before_send"]
    elif template_id != "T2-chain-01":
        raise KeyError(template_id)

    plan: list = []
    amounts = list(init); received = [False] * n
    for _ in range(target_len):
        ops = _legal_ops(amounts, received, caps, edges, rules)
        if not ops:
            break
        if rng.random() < 0.7:
            small = [op for op in ops if op[2] == 1]
            op = rng.choice(small) if small else rng.choice(ops)
        else:
            op = rng.choice(ops)
        plan.append(op)
        i, j, amt = op
        amounts[i] -= amt; amounts[j] += amt; received[j] = True

    if not (bucket["ref_len"][0] <= len(plan) <= bucket["ref_len"][1]):
        return None  # 实际长度验收（游走可能枯竭提前停）
    touched = _touched_rules(plan, rules)
    if not plan or touched != set(rule_tags) or amounts == init:
        return None
    base = {"n": n, "init": init, "caps": caps, "edges": edges,
            "rules": rules, "goal": amounts, "max_steps": target_len + 2}
    ms = bfs_min_steps(base)
    if ms is None:
        return None
    if rules:
        # 绑定验收: 去掉规则后最短步数必须严格变短, 否则规则是装饰
        wo = dict(base); wo["rules"] = []
        ms_wo = bfs_min_steps(wo)
        if ms_wo is None or ms <= ms_wo:
            return None
    params = dict(base)
    params["max_steps"] = ms + rng.randint(1, 2)
    return params, plan, rule_tags


def _touched_rules(plan, rules):
    tags = set()
    for r in rules:
        if any(op[0] == r["cont"] for op in plan):
            if r["type"] == "threshold":
                tags.add("respect_threshold")
            else:
                tags.add("receive_before_send")
    return tags


def gen(template_id: str, rng: random.Random, bucket: dict) -> dict:
    for _ in range(200):
        got = _try_gen(template_id, rng, bucket)
        if got:
            params, plan, rule_tags = got
            break
    else:
        raise RuntimeError(f"{template_id} 生成失败")
    out = recompute(params)
    out["complexity"]["ref_len"] = len(plan)
    out["trajectory"] = {"plan": plan, "state_after": _trace(params, plan)}
    out["z"]["Z3"] = ["forward_chain"] + rule_tags
    out["meta_ref_plan"] = plan
    return out


def _trace(params, plan):
    amounts = list(params["init"])
    snap = [list(amounts)]
    for i, j, amt in plan:
        amounts[i] -= amt; amounts[j] += amt
        snap.append(list(amounts))
    return snap


def recompute(params: dict) -> dict:
    """gold 重算（生成与反事实共用入口）。"""
    ms = bfs_min_steps(params)
    z1 = {"init": params["init"], "caps": params["caps"], "goal": params["goal"]}
    z2 = {"edges": params["edges"], "rules": params["rules"],
          "capacity": True, "conservation": True}
    if ms is None:
        answer = {"unreachable": True}
        trajectory = None
        z3 = ["unreachable"]
    else:
        plan = canonical_plan(params)
        answer = {"ops": plan, "min_steps": ms}
        trajectory = {"plan": plan, "state_after": _trace(params, plan)}
        z3 = ["forward_chain"]
        for r in params["rules"]:
            z3.append("respect_threshold" if r["type"] == "threshold"
                      else "receive_before_send")
    complexity = {"n": params["n"], "total": sum(params["init"]),
                  "min_steps": ms}
    return {"params": params, "answer": answer, "trajectory": trajectory,
            "z": {"Z1": z1, "Z2": z2, "Z3": z3}, "complexity": complexity}


# ---------- 视角渲染 ----------

def _rule_zh(r):
    if r["type"] == "threshold":
        return f"c{r['cont']} 的当前量 ≥ {r['k']} 时才允许从 c{r['cont']} 转出"
    return f"c{r['cont']} 至少接收过一次转移后，才允许从 c{r['cont']} 转出"


def _vec(name, xs):
    return name + " = (" + ", ".join(str(x) for x in xs) + ")"


def render_views(struct: Structure, style: str) -> dict:
    p = struct.params
    init, caps, goal = p["init"], p["caps"], p["goal"]
    edges = p["edges"]; rules = p["rules"]

    if style == "plain":
        nl = (f"有 {p['n']} 个容器 c0..c{p['n'] - 1}。初始量 {_vec('', init).strip()}，"
              f"容量 {_vec('', caps).strip()}。允许转移方向："
              + "、".join(f"c{i}→c{j}" for i, j in edges) + "。")
        for r in rules:
            nl += f"规则：{_rule_zh(r)}。"
        nl += (f"每次转移需指定源、目标与数量；转出后源不为负，转入后不超过容量。"
               f"目标是最终各容器量达到 {_vec('', goal).strip()}，"
               f"步数不超过 {p['max_steps']}。请给出操作序列（如 c0→c1:3）。")
    elif style == "alt_formal":
        nl = (f"V={{c0..c{p['n'] - 1}}}; a0={tuple(init)}; cap={tuple(caps)}; "
              f"E={{{', '.join(f'c{i}→c{j}' for i, j in edges)}}}; ")
        for r in rules:
            if r["type"] == "threshold":
                nl += f"out(c{r['cont']}) ⇒ a(c{r['cont']})≥{r['k']}; "
            else:
                nl += f"out(c{r['cont']}) ⇒ received(c{r['cont']}); "
        nl += f"a*={tuple(goal)}; steps≤{p['max_steps']}。求合法操作序列。"
    elif style == "alt_story":
        nl = (f"仓库里有 {p['n']} 个水箱 c0..c{p['n'] - 1}，现在存水 {_vec('', init).strip()}，"
              f"各箱上限 {_vec('', caps).strip()}。水泵只能沿这些方向抽水："
              + "、".join(f"c{i}→c{j}" for i, j in edges) + "。")
        for r in rules:
            nl += f"注意：{_rule_zh(r)}。"
        nl += (f"抽水时源箱不能被抽空到负数，目标箱不能溢出。最终希望各箱水量恰好是 "
               f"{_vec('', goal).strip()}，最多抽 {p['max_steps']} 次。请给出每次抽水方案。")
    else:
        raise ValueError(f"未注册风格: {style}")

    js = json.dumps({"template_id": struct.template_id, "params": p},
                    ensure_ascii=False, sort_keys=True)

    math = (f"a0={tuple(init)}; cap={tuple(caps)}; "
            f"E={{{', '.join(f'c{i}→c{j}' for i, j in edges)}}}; "
            f"Σa=const; 0≤a≤cap")
    for r in rules:
        math += ("; " + (f"out(c{r['cont']})⇒a(c{r['cont']})≥{r['k']}"
                         if r["type"] == "threshold"
                         else f"out(c{r['cont']})⇒received(c{r['cont']})"))
    math += f"; a*={tuple(goal)}; steps≤{p['max_steps']}"

    lines = [f"n = {p['n']}",
             f"a = {init!r}",
             f"cap = {caps!r}",
             f"EDGES = {edges!r}"]
    for r in rules:
        if r["type"] == "threshold":
            lines.append(f"RULE: out of c{r['cont']} requires a[c{r['cont']}] >= {r['k']}")
        else:
            lines.append(f"RULE: out of c{r['cont']} requires c{r['cont']} received before")
    lines.append(f"GOAL = {goal!r}  within {p['max_steps']} moves")
    code = "\n".join(lines)

    return {"nl": nl, "json": js, "math": math, "code": code}


def to_structure(template_id: str, params: dict, complexity: dict) -> Structure:
    return Structure("T2", template_id, params, complexity)
