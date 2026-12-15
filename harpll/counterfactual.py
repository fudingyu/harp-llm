"""反事实对生成（规范 §5.2: 每次恰好修改一个约束/前提/目标原子）。

实现为"单叶子修改 + oracle 重算": leaf_diff == 1 由审计 A6 校验。
T1: 增/删一个障碍格; T2: 改一个容量或一条规则阈值; T4: 改一个常数原子。
flip=True 表示 gold 答案改变; flip=False 即"不变条件"样本（稳定率评测用）。
"""
from __future__ import annotations

import random

from . import t1_path, t2_transfer, t4_program
from .structure import Structure, flatten, leaf_diff


def single_atom_diff(fam: str, a: dict, b: dict) -> int:
    """单原子差异数。T1 障碍按集合比较（排序列表删中间元素会整体位移,
    叶子路径比较会把一次删除数成 2）; 其余族就地编辑, 用叶子路径。"""
    if fam == "T1":
        sa = {tuple(o) for o in a["obstacles"]}
        sb = {tuple(o) for o in b["obstacles"]}
        rest_a = {k: v for k, v in flatten(a).items() if not k.startswith("obstacles")}
        rest_b = {k: v for k, v in flatten(b).items() if not k.startswith("obstacles")}
        return (1 if len(sa ^ sb) else 0) + (0 if rest_a == rest_b else 99)
    return len(leaf_diff(a, b))


def _perturb_t1(params: dict, rng) -> dict:
    p = dict(params)
    obs = [list(o) for o in p["obstacles"]]
    if obs and rng.random() < 0.6:
        obs.pop(rng.randrange(len(obs)))
    else:
        blocked = {tuple(o) for o in obs} | {tuple(p["start"]), tuple(p["goal"])}
        if p["gate"]:
            blocked |= {tuple(p["gate"]["switch"]), tuple(p["gate"]["gate_cell"])}
        free = t1_path._free_cells(p["w"], p["h"], blocked)
        if not free:
            return params
        obs.append(list(rng.choice(free)))
    p["obstacles"] = sorted(obs)
    return p


def _perturb_t2(params: dict, rng) -> dict:
    p = json_copy(params)
    if p["rules"] and rng.random() < 0.4:
        r = p["rules"][rng.randrange(len(p["rules"]))]
        if r["type"] == "threshold":
            r["k"] = max(1, r["k"] + rng.choice((-1, 1)))
        else:
            r["cont"] = min(p["n"] - 2, max(1, r["cont"] + rng.choice((-1, 1))))
    else:
        i = rng.randrange(p["n"])
        delta = rng.choice((-1, 1))
        p["caps"][i] = max(max(p["init"][i], 1), min(p["caps"][i] + delta, p["caps"][i] + 2))
    return p


def _perturb_t4(params: dict, rng) -> dict:
    atoms = t4_program.editable_atoms(params)
    path, cur = rng.choice(atoms)
    new = cur + rng.choice((-1, 1, 2, -2))
    if path.endswith(".1") and new < 1:  # repeat 次数 ≥ 1
        new = cur + 1
    return t4_program.apply_atom(params, path, new)


def json_copy(x):
    import json
    return json.loads(json.dumps(x))


_FAM = {"T1": (_perturb_t1, t1_path.recompute),
        "T2": (_perturb_t2, t2_transfer.recompute),
        "T4": (_perturb_t4, t4_program.recompute)}


def make_counterfactual(base: dict, rng: random.Random) -> dict | None:
    """base = 家族 gen/recompute 输出（须含 "_family": "T1|T2|T4"）。
    返回反事实样本（单叶子 diff + oracle 重算）或 None。"""
    perturb, recompute = _FAM[base["_family"]]
    for _ in range(50):
        new_params = perturb(base["params"], rng)
        if single_atom_diff(base["_family"], base["params"], new_params) != 1:
            continue
        out = recompute(new_params)
        flip = out["answer"] != base["answer"]
        out["_family"] = base["_family"]
        out["meta_cf"] = {"flip": flip}
        return out
    return None
