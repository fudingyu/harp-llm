"""T4 程序执行: 生成器 + 解释器 oracle + 视角渲染。

params 规范化 schema:
  prog       语句列表（嵌套）:
             ["set", var, int] / ["copy", dst, src] / ["add", var, int]
             ["if", var, op, const, then_body, else_body]  op ∈ {>=,<=,==,>,<}
             ["repeat", k, body]   （body 内不得再含 repeat, v0 循环嵌套 ≤1）
  query_var  求终值的变量

任务: 给出程序执行后 query_var 的终值（确定值, 整数精确匹配）。
oracle: 解释器逐步执行并记录 trace（供 Z3/轨迹）。
"""
from __future__ import annotations

import json
import random

from .structure import Structure

_OPS = (">=", "<=", "==", ">", "<")


def _compare(v, op, c) -> bool:
    return {">=": v >= c, "<=": v <= c, "==": v == c,
            ">": v > c, "<": v < c}[op]


def interpret(prog: list):
    """执行程序。返回 (vars, trace, branch_taken, loop_iters)。"""
    vars: dict = {}
    trace: list = []
    branch_taken = 0
    loop_iters = 0

    def run(body, depth):
        nonlocal branch_taken, loop_iters
        for st in body:
            op = st[0]
            if op == "set":
                vars[st[1]] = st[2]
            elif op == "copy":
                vars[st[1]] = vars[st[2]]
            elif op == "add":
                vars[st[1]] = vars.get(st[1], 0) + st[2]
            elif op == "if":
                taken = _compare(vars[st[1]], st[2], st[3])
                branch_taken += 1
                run(st[4] if taken else st[5], depth + 1)
            elif op == "repeat":
                for _ in range(st[1]):
                    loop_iters += 1
                    run(st[2], depth + 1)
            else:
                raise ValueError(f"未知语句: {op}")
            trace.append({"stmt": st, "vars": dict(vars)})

    run(prog, 0)
    return vars, trace, branch_taken, loop_iters


def verify(params: dict, value) -> dict:
    """候选答案 = query_var 终值（整数）。"""
    if not isinstance(value, int):
        return {"ok": False, "reason": "bad_type"}
    vars, _, _, _ = interpret(params["prog"])
    ok = vars.get(params["query_var"]) == value
    return {"ok": ok, "reason": "ok" if ok else "value_mismatch",
            "gold": vars.get(params["query_var"])}


# ---------- 生成 ----------

def _count_stmts(prog) -> int:
    n = 0
    for st in prog:
        n += 1
        if st[0] == "if":
            n += _count_stmts(st[4]) + _count_stmts(st[5])
        elif st[0] == "repeat":
            n += _count_stmts(st[2])
    return n


def _max_k(prog) -> int:
    best = 1
    for st in prog:
        if st[0] == "repeat":
            best = max(best, st[1], _max_k(st[2]))
        elif st[0] == "if":
            best = max(best, _max_k(st[4]), _max_k(st[5]))
    return best


def sensitivity(params: dict) -> dict:
    """装饰性验收: 翻转每个 if 常数/循环次数 ±1, gold 答案是否改变。

    branch_relevant == branch_total 且 loop_relevant == loop_total
    → 程序里每个分支/循环都对答案有真实影响（非装饰）。
    """
    base = interpret(params["prog"])[0][params["query_var"]]
    out = {"branch_total": 0, "branch_relevant": 0,
           "loop_total": 0, "loop_relevant": 0}
    for path, cur in editable_atoms(params):
        kind = ("branch" if path.endswith(".3")
                else "loop" if path.endswith(".1") else None)
        if kind is None:
            continue
        out[f"{kind}_total"] += 1
        for delta in (-1, 1):
            new = cur + delta
            if kind == "loop" and new < 1:
                continue
            np_ = apply_atom(params, path, new)
            if interpret(np_["prog"])[0][params["query_var"]] != base:
                out[f"{kind}_relevant"] += 1
                break
    return out


def _borderline_consts(prog: list, rng: random.Random) -> None:
    """把每个 if 的比较常数调到首次执行时变量值 ±1 内 → 条件临界,
    翻转常数即翻转走向（就地修改, prog 须为新建结构）。"""
    _, trace, _, _ = interpret(prog)
    seen = set()
    for entry in trace:
        st = entry["stmt"]
        if st[0] == "if" and id(st) not in seen:
            seen.add(id(st))
            v = entry["vars"].get(st[1], 0)
            st[3] = v + rng.choice((-1, 0, 1))


def _try_gen(template_id, rng, bucket):
    vars_n = rng.randint(2, 3)
    names = [f"x{i}" for i in range(vars_n)]
    qv = rng.choice(names)
    prog: list = []
    defined = set()
    # 常数范围拉开（答案值分布防坍缩; v0 是 [-3, 6]）
    for v in names:
        prog.append(["set", v, rng.randint(-6, 9)])
        defined.add(v)

    def arith_into(body_len):
        body = []
        for _ in range(body_len):
            v = rng.choice(sorted(defined))
            body.append(["add", v, rng.randint(-5, 7)])
        return body

    seq_n = max(1, bucket["stmts"][0] // 2)
    seq = []
    for _ in range(rng.randint(seq_n, seq_n + 2)):
        r = rng.random()
        if r < 0.5:
            seq.append(["add", rng.choice(sorted(defined)), rng.randint(-5, 7)])
        else:
            seq.append(["copy", rng.choice(sorted(defined)),
                        rng.choice(sorted(defined))])
    prog += seq

    if template_id == "T4-branch-01":
        # 分支两侧以不同常数改动查询变量 → 走向必然影响答案
        a = rng.randint(1, 3); b = rng.randint(1, 3)
        if a == b:
            b += 1
        prog.append(["if", rng.choice(sorted(defined)), rng.choice(_OPS), 0,
                     [["add", qv, a]], [["add", qv, -b]]])
    elif template_id == "T4-loop-01":
        # 循环体必改查询变量 → 次数 k 必然影响答案
        body = [["add", qv, rng.choice([-2, -1, 1, 2])]]
        if rng.random() < 0.5:
            body.append(["add", rng.choice(sorted(defined)), rng.randint(-3, 5)])
        prog.append(["repeat", rng.randint(*bucket["k"]), body])
    elif template_id == "T4-branchloop-01":
        a = rng.randint(1, 3); b = rng.randint(1, 3)
        if a == b:
            b += 1
        inner = ["if", rng.choice(sorted(defined)), rng.choice(_OPS), 0,
                 [["add", qv, a]], [["add", qv, -b]]]
        prog.append(["repeat", rng.randint(*bucket["k"]), [inner]])
    elif template_id != "T4-seq-01":
        raise KeyError(template_id)

    if _count_stmts(prog) < bucket["stmts"][0]:
        prog += arith_into(bucket["stmts"][0] - _count_stmts(prog))
    if _count_stmts(prog) > bucket["stmts"][1]:
        return None

    if template_id in ("T4-branch-01", "T4-branchloop-01"):
        _borderline_consts(prog, rng)
    params = {"prog": prog, "query_var": qv}
    # 装饰性验收: 每个分支/循环都必须真实影响答案
    sens = sensitivity(params)
    if template_id in ("T4-branch-01", "T4-branchloop-01"):
        if sens["branch_total"] == 0 or sens["branch_relevant"] != sens["branch_total"]:
            return None
    if template_id == "T4-loop-01":
        if sens["loop_total"] == 0 or sens["loop_relevant"] != sens["loop_total"]:
            return None
    return params


def gen(template_id: str, rng: random.Random, bucket: dict) -> dict:
    for _ in range(300):
        got = _try_gen(template_id, rng, bucket)
        if got:
            params = got
            out = recompute(params)
            out["complexity"]["stmts"] = _count_stmts(params["prog"])
            out["complexity"]["k"] = _max_k(params["prog"])
            return out
    raise RuntimeError(f"{template_id} 生成失败")


def recompute(params: dict) -> dict:
    vars, trace, branch_taken, loop_iters = interpret(params["prog"])
    value = vars[params["query_var"]]
    z1 = {"init": {st[1]: st[2] for st in params["prog"] if st[0] == "set"},
          "query_var": params["query_var"]}
    z2 = {"conds": [[st[1], st[2], st[3]] for st in _walk(params["prog"])
                    if st[0] == "if"],
          "loop_ks": [st[1] for st in _walk(params["prog"]) if st[0] == "repeat"]}
    z3 = {"skeleton": ["seq"] + (["branch"] if z2["conds"] else [])
          + (["loop"] if z2["loop_ks"] else []),
          "branch_taken": branch_taken, "loop_iters": loop_iters}
    answer = {"value": value}
    complexity = {"stmts": _count_stmts(params["prog"]), "k": _max_k(params["prog"])}
    return {"params": params, "answer": answer,
            "trajectory": {"trace": trace},
            "z": {"Z1": z1, "Z2": z2, "Z3": z3}, "complexity": complexity}


def _walk(prog):
    for st in prog:
        yield st
        if st[0] == "if":
            yield from _walk(st[4]); yield from _walk(st[5])
        elif st[0] == "repeat":
            yield from _walk(st[2])


# ---------- 反事实可编辑原子 ----------

def editable_atoms(params: dict) -> list:
    """返回可单点修改的 (路径, 当前值) 列表（恰好改一个叶子 → 审计 A6）。"""
    atoms = []

    def walk(prog, path):
        for idx, st in enumerate(prog):
            p = f"{path}.{idx}"
            if st[0] in ("set", "add"):
                atoms.append((p + ".2", st[2]))
            elif st[0] == "if":
                atoms.append((p + ".3", st[3]))
                walk(st[4], p + ".4"); walk(st[5], p + ".5")
            elif st[0] == "repeat":
                atoms.append((p + ".1", st[1]))
                walk(st[2], p + ".2")

    walk(params["prog"], "prog")
    return atoms


def apply_atom(params: dict, path: str, new_value) -> dict:
    parts = [int(x) for x in path.split(".")[1:]]
    prog = json.loads(json.dumps(params["prog"]))

    def get(node, ps):
        return node[ps[0]] if len(ps) == 1 else get(node[ps[0]], ps[1:])

    get(prog, parts[:-1])[parts[-1]] = new_value
    return {"prog": prog, "query_var": params["query_var"]}


# ---------- 视角渲染 ----------

def _cmp_zh(op):
    return {">=": "≥", "<=": "≤", "==": "=", ">": ">", "<": "<"}[op]


def _render_stmt(st, indent=0) -> list:
    pad = "    " * indent
    if st[0] == "set":
        return [f"{pad}{st[1]} = {st[2]}"]
    if st[0] == "copy":
        return [f"{pad}{st[1]} = {st[2]}"]
    if st[0] == "add":
        op = "+" if st[2] >= 0 else "-"
        return [f"{pad}{st[1]} = {st[1]} {op} {abs(st[2])}"]
    if st[0] == "if":
        out = [f"{pad}if {st[1]} {_cmp_zh(st[2])} {st[3]}:"]
        out += _render_stmts(st[4], indent + 1) or [f"{pad}    pass"]
        out.append(f"{pad}else:")
        out += _render_stmts(st[5], indent + 1) or [f"{pad}    pass"]
        return out
    if st[0] == "repeat":
        out = [f"{pad}for _ in range({st[1]}):"]
        out += _render_stmts(st[2], indent + 1) or [f"{pad}    pass"]
        return out
    raise ValueError(st)


def _render_stmts(body, indent):
    lines: list = []
    for st in body:
        lines += _render_stmt(st, indent)
    return lines


def _math_stmt(st):
    if st[0] in ("set", "copy"):
        return f"{st[1]}:={st[2]}"
    if st[0] == "add":
        return f"{st[1]}:={st[1]}{'+' if st[2] >= 0 else '-'}{abs(st[2])}"
    if st[0] == "if":
        then = ";".join(_math_stmt(s) for s in st[4]) or "∅"
        els = ";".join(_math_stmt(s) for s in st[5]) or "∅"
        return f"若{st[1]}{_cmp_zh(st[2])}{st[3]} 则({then}) 否则({els})"
    if st[0] == "repeat":
        body = ";".join(_math_stmt(s) for s in st[2])
        return f"重复{st[1]}次({body})"
    raise ValueError(st)


def render_views(struct: Structure, style: str) -> dict:
    p = struct.params
    prog, qv = p["prog"], p["query_var"]
    inits = {st[1]: st[2] for st in prog if st[0] == "set"}
    body_txt = "；".join(_math_stmt(st) for st in prog if st[0] != "set")
    conds = [[st[1], st[2], st[3]] for st in _walk(prog) if st[0] == "if"]

    if style == "plain":
        nl = ("程序变量初始值：" +
              "，".join(f"{k} = {v}" for k, v in inits.items()) + "。执行：")
        nl += body_txt + "。"
        nl += f"请给出程序执行结束后 {qv} 的值（整数）。"
    elif style == "alt_formal":
        nl = f"{body_txt}；求 {qv} 的终值。初始: " + \
             ", ".join(f"{k}:={v}" for k, v in inits.items()) + "。"
    elif style == "alt_story":
        nl = ("流水线上有几个计数器：" +
              "，".join(f"{k} 表显示 {v}" for k, v in inits.items()) + "。")
        nl += "随后机器按顺序动作：" + body_txt + "。"
        nl += f"问全部动作做完后，{qv} 表显示多少？"
    else:
        raise ValueError(f"未注册风格: {style}")

    js = json.dumps({"template_id": struct.template_id,
                     "prog": prog, "query_var": qv},
                    ensure_ascii=False, sort_keys=True)

    math = "; ".join(_math_stmt(st) for st in prog) + f"; 求 {qv}"

    code = "\n".join(_render_stmts(prog, 0))
    code += f"\n# 问: 程序结束后 {qv} = ?"

    return {"nl": nl, "json": js, "math": math, "code": code}


def to_structure(template_id: str, params: dict, complexity: dict) -> Structure:
    return Structure("T4", template_id, params, complexity)
