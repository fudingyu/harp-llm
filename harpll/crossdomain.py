"""跨域影子映射 v0（核心#4; 规范 §3 ⭐ 共享结构）。

T1→T2: 把 T1 走廊样本的规范路径映射为 T2 链式转移实例——
  路径节点 c0..cL ↔ 沿途容器, 每步转 1 单位 ↔ 走一步;
  共享模式签名 seq_transit_local_feasibility（registry.PATTERN_SIGS）。
映射语义属研究假设的关键风险点, 待负责人评审后再扩展（规范 §11/O6 旁注）。
"""
from __future__ import annotations

import random

from . import registry, t2_transfer
from .structure import Structure

def t1_to_t2_shadow(t1_out: dict, src_sample_id: str, rng: random.Random | None = None) -> dict | None:
    cells = t1_out["trajectory"]["cells"]
    if cells is None:
        return None
    L = len(cells) - 1
    if L < 2:
        return None
    rng = rng or random.Random(0)
    # 多样化 1: caps 逐容器抖动（≥L 保证容量不束缚, min_steps 恒为 L）
    caps = [L + rng.randint(0, 2) for _ in range(L + 1)]
    # 多样化 2: init 拆分到前几个容器。等价性条件 = c0 必须占量
    # （最左有量容器为 c0 → 其质量需 L 次跨边 → min_steps 恒为 L）,
    # 余量撒在 c1..c3 不改变下界, 只改变 plan 形状
    a0 = rng.randint(1, L)
    init = [a0] + [0] * L
    rest = L - a0
    for _ in range(rest):
        init[rng.randint(1, min(3, L - 1))] += 1
    params = {
        "n": L + 1,
        "init": init,
        "caps": caps,
        "edges": [[k, k + 1] for k in range(L)],
        "rules": [],
        "goal": [0] * L + [L],
        "max_steps": L,
    }
    out = t2_transfer.recompute(params)
    if out["complexity"]["min_steps"] != L:
        return None
    out["_family"] = "T2"
    out["meta_cross"] = {
        "map": "T1->T2",
        "src_sample_id": src_sample_id,
        "src_pattern_sig": registry.PATTERN_SIGS.get("T1-corridor-01"),
        "dst_pattern_sig": registry.PATTERN_SIGS.get("T2-chain-01"),
    }
    out["complexity"]["ref_len"] = L
    out["trajectory"] = {"plan": out["answer"].get("ops"),
                         "state_after": t2_transfer._trace(params, out["answer"]["ops"])}
    return out


def to_structure(template_id: str, params: dict, complexity: dict) -> Structure:
    return Structure("T2", template_id, params, complexity)
