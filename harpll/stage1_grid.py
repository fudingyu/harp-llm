# -*- coding: utf-8 -*-
"""Stage 1 (S1-REC) 固定 24×24 符号网格编码与防泄露数据展开。

设计要点（docs/PREREG-STAGE1-15M-REC-2026-12-17.md §2 & §4.1）：
- 零 torch / transformers / 151k BPE 依赖，彻底消除尾空格错位与列宽 OOD 混杂；
- 统一 24×24 画布（右/下补 `#` 墙），恒定序列长度 609 tokens；
- 纯马尔可夫重绘：`has_switch=True` 时 `K` 与 `X` 重绘为 `.`，`S` 覆盖当前坐标；
- 严格先过滤 `family=='T1' and split_role=='train' and not unreachable`，
  再按 `base_id`（D4 源题 ID）与 `param_hash` 联合分组做 90/10 切分，杜绝跨集泄露。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll.t1_value import ACTIONS, T1Env

CANVAS_H = 24
CANVAS_W = 24
VOCAB_SIZE = 64
HEAD_LEN = 8
ROW_STRIDE = CANVAS_W + 1  # 24 cells + <NL>
SEQ_LEN = HEAD_LEN + CANVAS_H * ROW_STRIDE + 1  # 8 + 600 + 1 = 609

PAD_ID = 0
BOS_ID = 1
SEP_ID = 2
NL_ID = 3
ACT_ID = 4

GLYPH_TO_ID = {".": 5, "#": 6, "S": 7, "G": 8, "K": 9, "X": 10}
ID_TO_GLYPH = {v: k for k, v in GLYPH_TO_ID.items()}
INT_OFFSET = 11  # INT_0..INT_24 -> token 11..35
MAX_INT_VAL = 24

ACT_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}

# selftest 默认检查的目录（含三套评测集：它们才是 <=24x24 画布护栏最该守的对象）
SELFTEST_DIRS = (
    "data/pilot_v8", "data/ood_len2", "data/ood_len3",
    "data/rot_r180", "data/rot_fliph",
    "data/mix_M50_d4_g2d",
    "data/e17_eval_orig", "data/e17_eval_rot180", "data/e17_eval_rotfliph",
)


def int_token(val: int) -> int:
    """将 0..24 坐标或尺寸映射为单整数符号 token。"""
    iv = int(val)
    if not (0 <= iv <= MAX_INT_VAL):
        raise ValueError(f"坐标/尺寸越界 (要求 0..{MAX_INT_VAL}): {val}")
    return INT_OFFSET + iv


def base_problem_id(rec: dict) -> str:
    """取原题 ID；D4 增广样本指向其源题 sample_id，避免旋转变体跨集泄露。"""
    d4 = rec.get("d4")
    if isinstance(d4, dict) and d4.get("src"):
        return str(d4["src"])
    return str(rec["sample_id"])


def _param_hash(rec: dict) -> str:
    sid = rec.get("struct_id")
    if isinstance(sid, dict) and sid.get("param_hash"):
        return str(sid["param_hash"])
    return json.dumps(rec["params"], sort_keys=True, ensure_ascii=False)


def _check_cell(rc, h: int, w: int, label: str) -> tuple[int, int]:
    r, c = int(rc[0]), int(rc[1])
    if not (0 <= r < h and 0 <= c < w):
        raise ValueError(f"{label} 坐标 ({r},{c}) 超出网格范围 ({h},{w})")
    return r, c


def encode_state(params: dict, state: tuple[int, int, bool]) -> list[int]:
    """将当前环境状态渲染为固定 609 tokens 符号序列。"""
    h = int(params["h"])
    w = int(params["w"])
    if not (1 <= h <= CANVAS_H and 1 <= w <= CANVAS_W):
        raise ValueError(f"网格尺寸 {h}×{w} 超出画布上限 {CANVAS_H}×{CANVAS_W}")

    cur_r, cur_c = _check_cell((state[0], state[1]), h, w, "cur")
    has_switch = bool(state[2])
    goal_r, goal_c = _check_cell(params["goal"], h, w, "goal")

    wall_id = GLYPH_TO_ID["#"]
    free_id = GLYPH_TO_ID["."]
    grid = [[wall_id] * CANVAS_W for _ in range(CANVAS_H)]
    for r in range(h):
        for c in range(w):
            grid[r][c] = free_id

    for obs in params.get("obstacles", ()):
        or_, oc = _check_cell(obs, h, w, "obstacle")
        grid[or_][oc] = wall_id

    grid[goal_r][goal_c] = GLYPH_TO_ID["G"]

    gate = params.get("gate")
    if gate and not has_switch:
        sw_r, sw_c = _check_cell(gate["switch"], h, w, "switch")
        gc_r, gc_c = _check_cell(gate["gate_cell"], h, w, "gate_cell")
        grid[sw_r][sw_c] = GLYPH_TO_ID["K"]
        grid[gc_r][gc_c] = GLYPH_TO_ID["X"]

    grid[cur_r][cur_c] = GLYPH_TO_ID["S"]

    seq = [
        BOS_ID,
        int_token(h),
        int_token(w),
        int_token(cur_r),
        int_token(cur_c),
        int_token(goal_r),
        int_token(goal_c),
        SEP_ID,
    ]
    for row in grid:
        seq.extend(row)
        seq.append(NL_ID)
    seq.append(ACT_ID)
    assert len(seq) == SEQ_LEN
    return seq


def expand_record(rec: dict) -> list[dict]:
    """将单条可达 T1 样本沿 gold 轨迹展开为单步监督样本列表。"""
    params = rec["params"]
    env = T1Env(params)
    s = env.init_state()
    actions = rec["answer"]["actions"]
    out = []
    for ga in actions:
        d0 = env.bfs(s)
        legal = set(env.legal(s))
        if ga not in legal:
            raise ValueError(f"{rec.get('sample_id')} gold 动作 {ga} 非法 @ {s}")
        legal_mask = [a in legal for a in ACTIONS]
        star_mask = [
            (a in legal and d0 is not None and env.bfs(env.step(s, a)) == d0 - 1)
            for a in ACTIONS
        ]
        bad_mask = [
            (legal_mask[i] and not star_mask[i]) for i in range(len(ACTIONS))
        ]
        out.append({
            "ids": encode_state(params, s),
            "gold": ACT_TO_IDX[ga],
            "star_mask": star_mask,
            "bad_mask": bad_mask,
            "legal_mask": legal_mask,
        })
        s = env.step(s, ga)
    return out


def split_train_val_records(
    records: list[dict], seed: int = 20261113, val_ratio: float = 0.1
) -> tuple[list[dict], list[dict], dict]:
    """过滤可达 train T1 样本，并按 D4 源题/参数哈希连通分量做 90/10 切分。"""
    t1_train = [
        r for r in records
        if r.get("family") == "T1"
        and r.get("split_role") == "train"
        and not (r.get("answer") or {}).get("unreachable")
        and (r.get("answer") or {}).get("actions")
    ]
    if not t1_train:
        raise ValueError("未找到可用的 family=='T1' 且 split_role=='train' 可达样本")

    # 若不同 base_id 恰好有相同 param_hash，合并为同一簇保证严格零交集
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hash_owner: dict[str, str] = {}
    for r in t1_train:
        bid = base_problem_id(r)
        parent.setdefault(bid, bid)
        ph = _param_hash(r)
        if ph in hash_owner:
            union(bid, hash_owner[ph])
        else:
            hash_owner[ph] = bid

    clusters: dict[str, list[dict]] = {}
    for r in t1_train:
        cid = find(base_problem_id(r))
        clusters.setdefault(cid, []).append(r)

    cids = sorted(clusters)
    rng = random.Random(seed)
    rng.shuffle(cids)
    n_val_groups = max(1, int(round(len(cids) * val_ratio))) if len(cids) >= 2 else 0
    val_cids = set(cids[:n_val_groups])

    train_recs, val_recs = [], []
    for cid in cids:
        (val_recs if cid in val_cids else train_recs).extend(clusters[cid])

    tr_bases = {base_problem_id(r) for r in train_recs}
    va_bases = {base_problem_id(r) for r in val_recs}
    tr_sids = {r["sample_id"] for r in train_recs}
    va_sids = {r["sample_id"] for r in val_recs}
    tr_hashes = {_param_hash(r) for r in train_recs}
    va_hashes = {_param_hash(r) for r in val_recs}
    assert not (tr_bases & va_bases), "train 与 iid_val 存在 D4 源题泄露"
    assert not (tr_sids & va_sids), "train 与 iid_val 存在 sample_id 重叠"
    assert not (tr_hashes & va_hashes), "train 与 iid_val 存在 param_hash 重叠"

    info = {
        "n_total_records": len(records),
        "n_t1_train_records": len(t1_train),
        "n_clusters": len(cids),
        "n_train_records": len(train_recs),
        "n_val_records": len(val_recs),
        "n_train_bases": len(tr_bases),
        "n_val_bases": len(va_bases),
    }
    return train_recs, val_recs, info


def _pack_steps(recs: list[dict]) -> dict[str, np.ndarray]:
    rows = []
    for r in recs:
        rows.extend(expand_record(r))
    if not rows:
        return {
            "ids": np.zeros((0, SEQ_LEN), dtype=np.uint8),
            "gold": np.zeros((0,), dtype=np.int64),
            "star_mask": np.zeros((0, 4), dtype=bool),
            "bad_mask": np.zeros((0, 4), dtype=bool),
            "legal_mask": np.zeros((0, 4), dtype=bool),
        }
    return {
        "ids": np.asarray([x["ids"] for x in rows], dtype=np.uint8),
        "gold": np.asarray([x["gold"] for x in rows], dtype=np.int64),
        "star_mask": np.asarray([x["star_mask"] for x in rows], dtype=bool),
        "bad_mask": np.asarray([x["bad_mask"] for x in rows], dtype=bool),
        "legal_mask": np.asarray([x["legal_mask"] for x in rows], dtype=bool),
    }


def build_stage1_dataset(
    data_dir: str, seed: int = 20261113, val_ratio: float = 0.1
) -> dict:
    """加载样本文件，做防泄露切分并打包为紧凑 NumPy 数组字典。"""
    fp = os.path.join(data_dir, "samples.jsonl") if os.path.isdir(data_dir) else data_dir
    with open(fp, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    train_recs, val_recs, info = split_train_val_records(
        records, seed=seed, val_ratio=val_ratio
    )
    train_data = _pack_steps(train_recs)
    val_data = _pack_steps(val_recs)
    info["n_train_steps"] = int(len(train_data["gold"]))
    info["n_val_steps"] = int(len(val_data["gold"]))
    return {"train": train_data, "val": val_data, "meta": info}


def selftest(data_dirs: list[str] | None = None) -> None:
    """零 GPU 编码与切分不变量自检。"""
    # 1) 门开启前后画布与覆盖校验
    p_gate = {
        "w": 4, "h": 3,
        "start": [0, 0], "goal": [0, 3],
        "obstacles": [[0, 1]],
        "gate": {"switch": [1, 0], "gate_cell": [1, 2]},
    }
    seq0 = encode_state(p_gate, (0, 0, False))
    assert len(seq0) == SEQ_LEN
    assert seq0[0] == BOS_ID and seq0[7] == SEP_ID and seq0[-1] == ACT_ID
    canvas0 = [seq0[HEAD_LEN + r * ROW_STRIDE: HEAD_LEN + r * ROW_STRIDE + CANVAS_W]
               for r in range(CANVAS_H)]
    assert canvas0[0][0] == GLYPH_TO_ID["S"]
    assert canvas0[1][0] == GLYPH_TO_ID["K"]
    assert canvas0[1][2] == GLYPH_TO_ID["X"]
    assert canvas0[0][4] == GLYPH_TO_ID["#"]  # 右侧补墙
    assert canvas0[3][0] == GLYPH_TO_ID["#"]  # 下方补墙

    seq1 = encode_state(p_gate, (1, 0, True))
    canvas1 = [seq1[HEAD_LEN + r * ROW_STRIDE: HEAD_LEN + r * ROW_STRIDE + CANVAS_W]
               for r in range(CANVAS_H)]
    assert canvas1[1][0] == GLYPH_TO_ID["S"]
    assert canvas1[1][2] == GLYPH_TO_ID["."]  # 门解锁后重绘为空地

    # 2) 检查现存数据集的 24×24 上限与防泄露切分
    dirs = data_dirs or list(SELFTEST_DIRS)
    checked_dirs = 0
    for d in dirs:
        fp = os.path.join(d, "samples.jsonl") if os.path.isdir(d) else d
        if not os.path.exists(fp):
            continue
        with open(fp, encoding="utf-8") as f:
            recs = [json.loads(l) for l in f if l.strip()]
        t1 = [r for r in recs if r.get("family") == "T1"]
        for r in t1:
            p = r["params"]
            assert 1 <= p["h"] <= CANVAS_H and 1 <= p["w"] <= CANVAS_W, (
                fp, r.get("sample_id"), p["h"], p["w"]
            )
            seq = encode_state(p, T1Env(p).init_state())
            assert len(seq) == SEQ_LEN
        checked_dirs += 1
        has_train = any(r.get("split_role") == "train" for r in t1)
        if has_train:
            tr, va, info = split_train_val_records(recs, seed=20261113)
            print(f"[stage1_grid] {d}: {info}", flush=True)
        else:
            print(f"[stage1_grid] {d}: checked T1={len(t1)} (<=24x24 OK)", flush=True)
    assert checked_dirs > 0, "未找到任何可检数据集"
    print("[stage1_grid] selftest PASS", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data", default="",
                    help="额外追加检查的目录（不替换默认列表；默认列表含三套 eval 集）")
    args = ap.parse_args(argv)
    if args.selftest:
        dirs = None
        if args.data:
            # 追加而非替换：换训练目录扫数据剂量时，三套评测集的 <=24x24 检查仍需保留
            default_dirs = list(SELFTEST_DIRS)
            dirs = default_dirs + ([args.data] if args.data not in default_dirs else [])
        selftest(dirs)


if __name__ == "__main__":
    main()
