"""底层结构五元组的规范化表示与结构 ID。

规范 §4: struct_id = family | template_id | param_hash
- params 一律使用位置化/规范化键（不含表层实体名），实体重命名不影响哈希。
- canonical 序列化: json sort_keys + 紧凑分隔符，保证键序无关。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

_MISS = object()


@dataclass
class Structure:
    family: str            # "T1" | "T2" | "T4"
    template_id: str       # 冻结模板注册表中的编号
    params: dict           # 规范化参数（五元组内容, 无表层命名）
    complexity: dict = field(default_factory=dict)

    def canonical(self) -> str:
        return json.dumps(
            {"family": self.family, "params": self.params},
            sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        )

    def param_hash(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()[:16]

    def struct_id(self) -> str:
        return f"{self.family}|{self.template_id}|{self.param_hash()}"


def flatten(obj, prefix: str = "") -> dict:
    """把嵌套 dict/list 展平为 {点路径: 叶子值}，用于反事实单原子 diff（审计 A6）。"""
    out: dict = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}.{i}"))
    else:
        out[prefix] = obj
    return out


def leaf_diff(a: dict, b: dict) -> list:
    """返回两份 params 之间取值不同/增删的叶子路径（排序）。"""
    fa, fb = flatten(a), flatten(b)
    keys = set(fa) | set(fb)
    return sorted(k for k in keys if fa.get(k, _MISS) != fb.get(k, _MISS))
