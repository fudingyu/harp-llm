"""冻结的模板注册表（规范 §5.3: 组合 OOD 以注册表为准，train 只抽样子集）。

split_role: train（该模板样本再按 param_hash 分 train/iid_val/iid_test）
            ood_comp（完整组合未在 train 出现; 原语均出现过, 审计 A5 校验）
风格库: train 只用 TRAIN_STYLES; ood_style 只用 HELDOUT_STYLES（审计 A7）。
PATTERN_SIGS: 跨域映射用（规范 §3 ⭐ 共享结构），v0 只注册 seq_transit。
"""

REGISTRY_VERSION = "v0.3"  # v0.3(2026-11-19, v7 轮):T1 三模板新增 train_long_t1
#   长路径桶(训练上限 12→14/10→14;严格低于 len_ood 下界 16/15,轴分离不破)
#   v0.2(2026-11-18, v5 轮):新增 train_short/train_long 增补桶
#   (仅 gen_v5 消费;gen.py 主流程不读这些键,对既有产出零影响)

TRAIN_STYLES = ["plain"]
HELDOUT_STYLES = ["alt_formal", "alt_story"]

TEMPLATES = [
    # ---- T1 路径规划 ----
    {"id": "T1-corridor-01", "family": "T1", "ood_axis": "path_len",
     "primitives": ["move", "obstacle_static"], "composition": "plain",
     "split_role": "train"},
    {"id": "T1-rooms-01", "family": "T1", "ood_axis": "path_len",
     "primitives": ["move", "obstacle_static", "doorway"], "composition": "plain",
     "split_role": "train"},
    {"id": "T1-gate-01", "family": "T1", "ood_axis": "path_len",
     "primitives": ["move", "obstacle_static", "conditional_passability"],
     "composition": "plain", "split_role": "train"},
    {"id": "T1-keydoor-01", "family": "T1", "ood_axis": "path_len",
     "primitives": ["move", "obstacle_static", "doorway", "conditional_passability"],
     "composition": "rooms+gate(复合)", "split_role": "ood_comp"},
    # ---- T2 资源转移 ----
    {"id": "T2-chain-01", "family": "T2", "ood_axis": "ref_len",
     "primitives": ["transfer", "capacity", "conservation"], "composition": "seq_chain",
     "split_role": "train"},
    {"id": "T2-rule-threshold-01", "family": "T2", "ood_axis": "ref_len",
     "primitives": ["transfer", "capacity", "conservation",
                    "conditional_permission_threshold"],
     "composition": "plain", "split_role": "train"},
    {"id": "T2-rule-order-01", "family": "T2", "ood_axis": "ref_len",
     "primitives": ["transfer", "capacity", "conservation", "permission_after_event"],
     "composition": "plain", "split_role": "train"},
    {"id": "T2-condchain-01", "family": "T2", "ood_axis": "ref_len",
     "primitives": ["transfer", "capacity", "conservation",
                    "conditional_permission_threshold", "permission_after_event"],
     "composition": "interacting_rules(复合)", "split_role": "ood_comp"},
    # ---- T4 程序执行 ----
    {"id": "T4-seq-01", "family": "T4", "ood_axis": "stmts",
     "primitives": ["assign_const", "assign_copy", "arith"], "composition": "plain",
     "split_role": "train"},
    {"id": "T4-branch-01", "family": "T4", "ood_axis": "stmts",
     "primitives": ["assign_const", "assign_copy", "arith", "if_else"],
     "composition": "plain", "split_role": "train"},
    {"id": "T4-loop-01", "family": "T4", "ood_axis": "k",
     "primitives": ["assign_const", "assign_copy", "arith", "bounded_loop"],
     "composition": "plain", "split_role": "train"},
    {"id": "T4-branchloop-01", "family": "T4", "ood_axis": "k",
     "primitives": ["assign_const", "assign_copy", "arith", "if_else", "bounded_loop"],
     "composition": "branch_in_loop(复合)", "split_role": "ood_comp"},
]

# 复杂度桶（规范 §2.3; 训练边界即预注册内容）。
# grid/stmts/n 为区间 [min, max]; path_len/ref_len 同; len_ood 为逐桶区间列表。
BUCKETS = {
    "T1-corridor-01": {
        # detour = 最短路 - 曼哈顿距离; ≥1 强制绕行（消灭装饰性障碍）。
        # 角到角目标下"可达⇒最短=曼哈顿"是定理（路径必跨每条反对角线）,
        # 绕行只在非对角（内部）目标上可能 → 目标距离用 goal_man 窗口控制,
        # train path_len ≤ 10+3=13 < len_ood ≥ 14+2=16, 轴上严格分离
        "train": {"grid": [5, 9], "goal_man": [4, 10], "detour": [1, 3],
                  "n_obs": [2, 8]},
        # v5 短计划桶(path 5):2-4 段几何不可行——S=goal_man≤2 时对角封锁
        # 恰好堵死角起点的全部邻居(验收=不可达),S=3 时 detour 下界=2;
        # 故绕行机制下最短可行路径=5(见 PREREG-v5 §8 变更记录 2026-11-18)
        "train_short": {"grid": [3, 4], "goal_man": [2, 3], "detour": [1, 2],
                        "n_obs": [2, 4]},
        # v7 长路径桶:path 13-15 严格 < len_ood 下界(goal_man≥14 + detour≥2=16)
        "train_long_t1": {"grid": [9, 11], "goal_man": [11, 14],
                          "detour": [2, 3], "path_len": [13, 15],
                          "n_obs": [4, 10]},
        "len_ood": [
            {"grid": [10, 12], "goal_man": [14, 20], "detour": [2, 6],
             "n_obs": [6, 14]},
            {"grid": [13, 15], "goal_man": [22, 26], "detour": [2, 10],
             "n_obs": [10, 20]},
        ],
    },
    "T1-rooms-01": {
        "train": {"grid": [5, 9], "goal_man": [4, 10], "detour": [1, 3],
                  "n_obs": [2, 6]},
        "train_short": {"grid": [3, 4], "goal_man": [2, 3], "detour": [1, 2],
                        "n_obs": [2, 4]},
        # v7 长路径桶:同 corridor,path 13-15 < 16
        "train_long_t1": {"grid": [9, 11], "goal_man": [11, 14],
                          "detour": [2, 3], "path_len": [13, 15],
                          "n_obs": [3, 8]},
        "len_ood": [
            {"grid": [10, 12], "goal_man": [14, 20], "detour": [2, 6],
             "n_obs": [4, 10]},
            {"grid": [13, 15], "goal_man": [22, 26], "detour": [2, 10],
             "n_obs": [6, 14]},
        ],
    },
    "T1-gate-01": {
        # 设计决策（轴隔离）: 门模板只考核"条件可通行"原语（门规则构造性 100% 绑定）,
        # extra 障碍刻意保持环境噪声（89% 装饰是接受的设计,不加绕行要求）——
        # 绕行轴归 corridor/rooms 专管,避免两轴纠缠破坏 ood_comp 归因。
        "train": {"grid": [5, 7], "path_len": [4, 10], "n_obs": [0, 3]},
        # v7 长路径桶:grid 7-8/path 11-14 严格 < len_ood 下界 15
        "train_long_t1": {"grid": [7, 8], "path_len": [11, 14], "n_obs": [1, 4]},
        "len_ood": [{"grid": [8, 10], "path_len": [15, 22], "n_obs": [1, 5]}],
    },
    "T1-keydoor-01": {  # ood_comp 用训练桶的复杂度（隔离"组合新颖"这一个变量）
        "train": {"grid": [5, 9], "path_len": [4, 12], "n_obs": [2, 6]},
        "len_ood": [],
    },
    "T2-chain-01": {
        "train": {"n": [2, 4], "cap": [3, 10], "ref_len": [1, 6]},
        # v5 φ 旋钮长链桶(n=5 解锁 ops 4-5,实测 38%≥4):ref_len 上限 6
        # 严格 < len_ood 下界 7,长度 OOD 轴分离保持
        "train_long": {"n": [5, 5], "cap": [3, 10], "ref_len": [5, 6]},
        "len_ood": [
            {"n": [5, 5], "cap": [3, 10], "ref_len": [7, 9]},
            {"n": [5, 5], "cap": [3, 10], "ref_len": [10, 13]},
        ],
    },
    "T2-rule-threshold-01": {
        "train": {"n": [3, 4], "cap": [3, 10], "ref_len": [2, 6]},
        "train_long": {"n": [5, 5], "cap": [3, 10], "ref_len": [4, 6]},
        "len_ood": [{"n": [5, 5], "cap": [3, 10], "ref_len": [7, 10]}],
    },
    "T2-rule-order-01": {
        "train": {"n": [3, 4], "cap": [3, 10], "ref_len": [2, 6]},
        "train_long": {"n": [5, 5], "cap": [3, 10], "ref_len": [4, 6]},
        "len_ood": [{"n": [5, 5], "cap": [3, 10], "ref_len": [7, 10]}],
    },
    "T2-condchain-01": {
        "train": {"n": [3, 4], "cap": [3, 10], "ref_len": [2, 6]},
        "len_ood": [],
    },
    "T4-seq-01": {
        "train": {"stmts": [4, 10], "k": [1, 1]},
        "len_ood": [{"stmts": [14, 20], "k": [1, 1]}],
    },
    "T4-branch-01": {
        "train": {"stmts": [5, 10], "k": [1, 1]},
        "len_ood": [{"stmts": [14, 20], "k": [1, 1]}],
    },
    "T4-loop-01": {
        "train": {"stmts": [5, 10], "k": [2, 3]},
        "len_ood": [{"stmts": [8, 14], "k": [5, 8]}],
    },
    "T4-branchloop-01": {
        "train": {"stmts": [5, 9], "k": [2, 3]},
        "len_ood": [],
    },
}

# 跨域共享模式签名（v0: T1 走廊 ↔ T2 链式转移; 映射语义需负责人评审）
PATTERN_SIGS = {
    "T1-corridor-01": "seq_transit_local_feasibility",
    "T2-chain-01": "seq_transit_local_feasibility",
}


def template(tpl_id: str) -> dict:
    for t in TEMPLATES:
        if t["id"] == tpl_id:
            return t
    raise KeyError(f"模板未注册: {tpl_id}")


def split_role(tpl_id: str) -> str:
    return template(tpl_id)["split_role"]


def family_templates(family: str, role: str | None = None) -> list[dict]:
    out = [t for t in TEMPLATES if t["family"] == family]
    if role is not None:
        out = [t for t in out if t["split_role"] == role]
    return out


def train_primitives(family: str) -> set:
    prim = set()
    for t in family_templates(family, "train"):
        prim.update(t["primitives"])
    return prim


def check_a5() -> list:
    """审计 A5(注册表静态部分): ood_comp 模板的原语集 ⊆ 该族 train 原语并集。"""
    bad = []
    for t in family_templates_role("ood_comp"):
        union = train_primitives(t["family"])
        extra = set(t["primitives"]) - union
        if extra:
            bad.append({"template": t["id"], "untrained_primitives": sorted(extra)})
    return bad


def family_templates_role(family: str | None = None, role: str = "ood_comp") -> list:
    out = TEMPLATES if family is None else [t for t in TEMPLATES if t["family"] == family]
    return [t for t in out if t["split_role"] == role]


def bucket(tpl_id: str, which: str) -> dict:
    return BUCKETS[tpl_id][which]
