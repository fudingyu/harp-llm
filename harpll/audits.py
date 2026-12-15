"""泄漏与有效性审计 A0–A7（规范 §7）。生成流水线门禁: 任一硬项不过 → 该批数据禁用。

A0  gold 可通过自家 oracle（oracle 自洽性）
A1  视角不泄露 gold 答案串
A2  （代码评审项, 静态）视角渲染只读 Structure —— 以函数签名约束保证
A3  模板级/参数级跨集零交集
A4  近重复相似度（信息项, 阈值 pilot 标定）
A5  注册表: ood_comp 原语 ⊆ train 原语并集
A6  反事实恰好单叶子差异
A7  风格库隔离
"""
from __future__ import annotations

import re

from . import registry
from .counterfactual import single_atom_diff
from .structure import leaf_diff

_INFO_ONLY = {"A4"}


def _answer_strings(family: str, answer: dict) -> list:
    if answer.get("unreachable"):
        return ["unreachable"]
    if family == "T1":
        acts = answer.get("actions") or []
        return [",".join(acts)] if len(acts) >= 3 else []
    if family == "T2":
        ops = answer.get("ops") or []
        return [";".join(f"{i}->{j}:{amt}" for i, j, amt in ops)] if ops else []
    if family == "T4":
        v = answer.get("value")
        return [f"答案:{v}", f"终值:{v}", f"answer:{v}", f"ANSWER:{v}"]
    return []


def _ngrams(text: str, n=5) -> set:
    t = re.sub(r"\s+", "", text.lower())
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run(samples: list, bases_by_id: dict | None = None) -> tuple[dict, bool]:
    """samples: 记录列表; bases_by_id: {sample_id: params}（反事实 A6 用）。"""
    report: dict = {}
    ok = True

    def gate(name, passed, detail):
        nonlocal ok
        report[name] = {"pass": bool(passed), **detail}
        if not passed and name not in _INFO_ONLY:
            ok = False

    # A0 gold 自洽
    from . import t1_path, t2_transfer, t4_program
    a0_bad = []
    for s in samples:
        fam, ans = s["family"], s["answer"]
        if fam == "T1":
            if ans.get("unreachable"):
                if t1_path.bfs_dist(s["params"]) is not None:
                    a0_bad.append({"id": s["sample_id"], "reason": "unreachable_but_path_exists"})
                continue
            v = t1_path.verify(s["params"], ans.get("actions", []))
            if not (v["ok"] and v.get("optimal")):
                a0_bad.append({"id": s["sample_id"], "reason": v["reason"]})
        elif fam == "T2":
            if ans.get("unreachable"):
                if t2_transfer.bfs_min_steps(s["params"]) is not None:
                    a0_bad.append({"id": s["sample_id"], "reason": "unreachable_but_goal_reachable"})
                continue
            v = t2_transfer.verify(s["params"], ans.get("ops", []))
            if not v["ok"]:
                a0_bad.append({"id": s["sample_id"], "reason": v["reason"]})
        elif fam == "T4":
            v = t4_program.verify(s["params"], ans.get("value"))
            if not v["ok"]:
                a0_bad.append({"id": s["sample_id"], "reason": v["reason"]})
    gate("A0_gold_passes_oracle", not a0_bad, {"checked": len(samples),
                                               "violations": a0_bad[:20]})

    # A1 视角答案泄露
    a1_bad = []
    for s in samples:
        for key, text in s["views"].items():
            for needle in _answer_strings(s["family"], s["answer"]):
                if needle and needle.lower() in text.lower():
                    a1_bad.append({"id": s["sample_id"], "view": key,
                                   "needle": needle[:40]})
    gate("A1_no_answer_in_views", not a1_bad,
         {"checked": len(samples), "violations": a1_bad[:20]})

    # A3 跨集零交集
    by_split: dict = {}
    for s in samples:
        by_split.setdefault(s["split_role"], []).append(s)
    train = by_split.get("train", [])
    a3_bad = []
    train_tpls = {s["template_id"] for s in train if s["family"] in ("T1", "T2", "T4")}
    comp_tpls = {s["template_id"] for s in by_split.get("ood_comp", [])}
    if train_tpls & comp_tpls:
        a3_bad.append({"kind": "template_overlap", "tpls": sorted(train_tpls & comp_tpls)})
    train_hashes = {(s["family"], s["struct_id"]["param_hash"]) for s in train}
    for other in ("iid_val", "iid_test", "ood_comp", "ood_len",
                  "ood_len2", "ood_len3", "ood_len4", "ood_domain",
                  "counterfactual"):
        # ood_style 豁免: 其设计即"同 param_hash 换风格"（规范 §5.2）,
        # 孪生配对由 A3b 单独把关
        ohash = {(s["family"], s["struct_id"]["param_hash"])
                 for s in by_split.get(other, [])}
        inter = train_hashes & ohash
        if inter:
            a3_bad.append({"kind": f"hash_overlap_{other}", "n": len(inter)})
    gate("A3_split_disjoint", not a3_bad, {"violations": a3_bad})

    # A3b 表达 OOD 孪生配对: 必须指向 train 中的同模板同 hash 不同风格样本
    by_id = {s["sample_id"]: s for s in samples}
    a3b_bad = []
    for s in by_split.get("ood_style", []):
        twin = by_id.get(s["meta"].get("style_of"))
        if (twin is None or twin["split_role"] != "train"
                or twin["template_id"] != s["template_id"]
                or twin["struct_id"]["param_hash"] != s["struct_id"]["param_hash"]
                or twin["style"] == s["style"]):
            a3b_bad.append({"id": s["sample_id"]})
    gate("A3b_style_twin_paired", not a3b_bad,
         {"checked": len(by_split.get("ood_style", [])), "violations": a3b_bad[:20]})

    # A4 近重复相似度（信息项）
    import random as _random
    rng4 = _random.Random(20261113)
    sims = []
    for fam in ("T1", "T2", "T4"):
        tr = [s for s in train if s["family"] == fam]
        te = [s for s in by_split.get("iid_test", []) if s["family"] == fam]
        for _ in range(min(200, len(te) * 10)):
            if not tr or not te:
                break
            a, b = rng4.choice(tr), rng4.choice(te)
            sims.append(_jaccard(_ngrams(a["views"]["nl"]), _ngrams(b["views"]["nl"])))
    info = {"max": max(sims) if sims else None,
            "mean": (sum(sims) / len(sims)) if sims else None,
            "note": "阈值 pilot 标定, 暂不设门"}
    gate("A4_near_dup_info", True, info)

    # A5 注册表原语约束
    a5_viol = registry.check_a5()
    gate("A5_comp_primitives_trained", not a5_viol,
         {"violations": a5_viol})

    # A6 反事实单叶子
    a6_bad = []
    if bases_by_id is not None:
        for s in by_split.get("counterfactual", []):
            base_params = bases_by_id.get(s["meta"].get("cf_of"))
            if base_params is None:
                a6_bad.append({"id": s["sample_id"], "kind": "base_missing"})
                continue
            d = single_atom_diff(s["family"], base_params, s["params"])
            if d != 1:
                a6_bad.append({"id": s["sample_id"], "diff_len": d})
    gate("A6_cf_single_atom", not a6_bad,
         {"checked": len(by_split.get("counterfactual", [])), "violations": a6_bad[:20]})

    # A7 风格隔离
    a7_bad = []
    for s in samples:
        if s["split_role"] == "ood_style":
            if s["style"] not in registry.HELDOUT_STYLES:
                a7_bad.append({"id": s["sample_id"], "style": s["style"]})
        elif s["style"] not in registry.TRAIN_STYLES:
            a7_bad.append({"id": s["sample_id"], "style": s["style"]})
    gate("A7_style_disjoint", not a7_bad,
         {"checked": len(samples), "violations": a7_bad[:20]})

    # A2（静态约定）: 记录性条目
    report["A2_view_pure_signature"] = {
        "pass": True,
        "note": "渲染函数签名只接受 Structure+style; 由代码评审维持"}
    return report, ok
