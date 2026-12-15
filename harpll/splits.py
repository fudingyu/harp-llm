"""结构级切分（规范 §5）。

- ood_comp: 注册表层面整体切分（模板级隔离）。
- ood_style: 由样本风格决定（held-out 风格库）。
- ood_len: 由生成桶决定（超出训练边界）。
- train/iid_val/iid_test: 同一训练模板内按 param_hash 确定性分桶（无需种子）。
"""
from __future__ import annotations

from . import registry

_TRAIN_FRAC = 0.85
_VAL_FRAC = 0.075


def assign(struct, *, style: str, is_len_ood: bool, len_bucket: int | None = None) -> str:
    role = registry.split_role(struct.template_id)
    if role == "ood_comp":
        return "ood_comp"
    if style in registry.HELDOUT_STYLES:
        return "ood_style"
    if is_len_ood:
        return "ood_len"
    # 同模板内按 param_hash 确定性分桶（可复现, 不依赖生成顺序）
    u = int(struct.param_hash()[:12], 16) / float(16 ** 12)
    if u < _TRAIN_FRAC:
        return "train"
    if u < _TRAIN_FRAC + _VAL_FRAC:
        return "iid_val"
    return "iid_test"
