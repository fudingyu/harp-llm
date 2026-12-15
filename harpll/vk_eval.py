# -*- coding: utf-8 -*-
"""独立评测器:加载任意 Vulkan 检查点,在冻结切分上评测(与训练解耦)。

规范依据:§10(评测协议)、§9.1.6(反事实一致性)、§9.4(三级探针)。
用法:
  python -m harpll.vk_eval --ckpt out/matrix_v1/seed20261113/B0/B0_vk.npz \
      --data out/pilot_v2 --out out/matrix_v1/seed20261113/B0/eval.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from . import pilot as cpu_pilot
from .vk_pilot import (GpuKernels, VkModel, Workspace, VkTinyTrainer,
                       pick_vulkan_adapter, repr_rows)


# ----------------------------------------------------------------------------
# 反事实一致性(规范 §9.1.6)
# ----------------------------------------------------------------------------

def counterfactual_metrics(eval_out: dict, recs_by_split: dict) -> dict:
    """flip 子集=应变正确率(答案应随约束改变);no-flip 子集=不变稳定率。"""
    cf = recs_by_split.get("counterfactual", [])
    if not cf:
        return {"skip": "无反事实切分"}
    flip = {"n": 0, "ok": 0}
    stable = {"n": 0, "ok": 0}
    for r in cf:
        ok = None
        # 从 eval_out 恢复该样本成败:eval_out 只存聚合 → 由调用方传入逐样本
        pass
    return {}


def eval_splits_detailed(tr, eval_splits, tok, cfg, g, eval_batch=8):
    """逐样本评测(供反事实一致性与最坏组分析)。返回 (聚合, 逐样本记录)。
    批化生成:批内样本右 PAD(causal 注意力下右侧 PAD 不污染有效位置),
    各样本取自己的"最后有效位置"logits 行做贪心——与单样本 batch=1 逐位一致。
    repr 冻结表征取自 <ans> 尾行(causal 下该行每步前向恒等,收尾单独前向取)。"""
    out = {}
    detail = {}
    V = len(tok.itos)
    for split, recs in eval_splits.items():
        rows = []
        for i0 in range(0, len(recs), eval_batch):
            batch_recs = recs[i0:i0 + eval_batch]
            Bn = len(batch_recs)
            built = [cpu_pilot.build_seq(tok, r, "nl", False, cfg.ctx - 40)
                     for r in batch_recs]
            prompts = [list(b[0]) for b in built]
            repr_pos = [min(b[1], len(p) - 1) for b, p in zip(built, prompts)]
            gen = [[] for _ in range(Bn)]
            alive = [True] * Bn
            for _ in range(40):
                cur_lens = [len(p) + len(g_) for p, g_ in zip(prompts, gen)]
                Tc = max(cur_lens)
                assert Tc <= cfg.ctx, f"生成超出 ctx: {Tc}"
                ids_flat = []
                for p, g_ in zip(prompts, gen):
                    ids_flat += p + g_ + [0] * (Tc - len(p) - len(g_))
                lg, _, _ = tr.forward(np.array(ids_flat, dtype=np.int32),
                                      Tc, Bn, save=False)
                logits = g.read(lg, Bn * Tc * V).reshape(Bn * Tc, V)
                for b in range(Bn):
                    if not alive[b]:
                        continue
                    nxt = int(np.argmax(logits[b * Tc + cur_lens[b] - 1]))
                    gen[b].append(nxt)
                    if nxt == cpu_pilot.EOS:
                        alive[b] = False
                if not any(alive):
                    break
            # 收尾:全批一次前向,取各样本 repr 位的冻结表征
            seq_lens = [len(p) + len(g_) for p, g_ in zip(prompts, gen)]
            Tc = max(seq_lens)
            ids_flat = []
            for p, g_ in zip(prompts, gen):
                ids_flat += p + g_ + [0] * (Tc - len(p) - len(g_))
            _, _, xf = tr.forward(np.array(ids_flat, dtype=np.int32),
                                  Tc, Bn, save=False)
            rep_rows = repr_pos  # repr_rows 的行号语义 = 各自序列内位置
            xf_rows = repr_rows(g, xf, rep_rows, Tc, Bn, cfg.d)
            for b, r in enumerate(batch_recs):
                text = tok.decode(gen[b])
                cand = cpu_pilot.parse_answer(r["family"], text)
                ok = cpu_pilot.verify_answer(r, cand)
                rows.append({"sample_id": r["sample_id"], "family": r["family"],
                             "ok": bool(ok), "feat": xf_rows[b],
                             "cf_flip": r.get("meta", {}).get("cf_flip"),
                             "template_id": r["template_id"]})
        agg_fam = {}
        for row in rows:
            pf = agg_fam.setdefault(row["family"], {"n": 0, "ok": 0})
            pf["n"] += 1
            pf["ok"] += int(row["ok"])
        n_ok = sum(p["ok"] for p in agg_fam.values())
        out[split] = {"n": len(recs),
                      "success": round(n_ok / max(len(recs), 1), 4),
                      "per_family": {k: round(v["ok"] / v["n"], 4)
                                     for k, v in agg_fam.items()}}
        detail[split] = rows
    return out, detail


def counterfactual_from_detail(detail: dict) -> dict:
    rows = detail.get("counterfactual", [])
    if not rows:
        return {"skip": "无反事实切分"}
    flip = [r for r in rows if r["cf_flip"]]
    stable = [r for r in rows if not r["cf_flip"]]
    return {
        "应变正确率(flip)": round(np.mean([r["ok"] for r in flip]), 4) if flip else None,
        "不变稳定率(stable)": round(np.mean([r["ok"] for r in stable]), 4) if stable else None,
        "n_flip": len(flip), "n_stable": len(stable),
    }


# ----------------------------------------------------------------------------
# 三级探针(规范 §9.4):Z1 实例量 / Z2 约束标志 / Z3 策略骨架
# 每级带 shuffled 控制;线性(岭)探针,冻结表征取自 <ans> 位
# ----------------------------------------------------------------------------

def _bucket(v, lo, hi, nb=10):
    return int(np.clip((v - lo) / (hi - lo + 1e-9) * nb, 0, nb - 1))


def z1_label(rec: dict) -> int:
    fam = rec["family"]
    if fam == "T1":
        c = rec.get("complexity") or rec.get("struct_id", {})
        pl = (c or {}).get("path_len", 8) if isinstance(c, dict) else 8
        return _bucket(pl, 4, 14)
    if fam == "T2":
        return _bucket(sum(rec["params"]["init"]), 1, 24)
    sets = [st[2] for st in rec["params"]["prog"] if st[0] == "set"]
    return _bucket(abs(sets[0]) if sets else 0, 0, 10)


def z3_label(rec: dict) -> int:
    fam = rec["family"]
    z3 = rec["z_labels"]["Z3"]
    if fam == "T1":
        c = rec.get("complexity") or {}
        pl = c.get("path_len", 8) if isinstance(c, dict) else 8
        return _bucket(pl, 4, 14)
    if fam == "T2":
        tags = z3 if isinstance(z3, list) else z3.get("skeleton", [])
        order = ["unreachable", "forward_chain", "respect_threshold",
                 "receive_before_send"]
        return order.index(tags[0]) if tags and tags[0] in order else 0
    sk = z3.get("skeleton", [])
    order = ["seq", "seq-branch", "seq-loop", "seq-branch-loop"]
    has_b = "branch" in sk
    has_l = "loop" in sk
    return order.index("seq" + ("-branch" if has_b else "") +
                       ("-loop" if has_l else ""))


def _ridge_probe(X, y, n_classes, lam=1.0):
    """闭式岭回归多分类(one-hot 目标)。返回 (acc, shuffled_acc)。"""
    rng = np.random.default_rng(0)
    Y = np.zeros((len(y), n_classes), np.float32)
    for i, c in enumerate(y):
        Y[i, c] = 1.0
    A = X.T @ X + lam * np.eye(X.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, X.T @ Y)
    pred = np.argmax(X @ W, axis=1)
    acc = float((pred == np.array(y)).mean())
    perm = rng.permutation(len(y))
    Ys = Y[perm]
    Ws = np.linalg.solve(A, X.T @ Ys)
    pred_s = np.argmax(X @ Ws, axis=1)
    acc_s = float((pred_s == np.array(y)).mean())
    return acc, acc_s


def probe_three_levels(detail: dict, recs_by_split: dict) -> dict:
    """train 池=iid_val+iid_test 特征;test 池=ood_comp。每级带 shuffled 控制。"""
    report = {}
    for fam in ("T1", "T2", "T4"):
        Xtr, labels = {"Z1": [], "Z2": [], "Z3": []}, {"Z1": [], "Z2": [], "Z3": []}
        for split in ("iid_val", "iid_test"):
            for row, r in zip(detail.get(split, []), recs_by_split.get(split, [])):
                if row["family"] != fam:
                    continue
                for lv in ("Z1", "Z2", "Z3"):
                    Xtr[lv].append(row["feat"])
                    labels[lv].append(r)
        # Z2 用现有二分类公式
        Xte = {"Z2": [], "Z1": [], "Z3": []}
        yte = {"Z2": [], "Z1": [], "Z3": []}
        for row, r in zip(detail.get("ood_comp", []), recs_by_split.get("ood_comp", [])):
            if row["family"] != fam:
                continue
            for lv in ("Z1", "Z2", "Z3"):
                Xte[lv].append(row["feat"])
                yte[lv].append(r)
        for lv in ("Z1", "Z2", "Z3"):
            if lv == "Z1":
                ytr = [z1_label(r) for r in labels["Z1"]]
                y_t = [z1_label(r) for r in yte["Z1"]]
            elif lv == "Z3":
                ytr = [z3_label(r) for r in labels["Z3"]]
                y_t = [z3_label(r) for r in yte["Z3"]]
            else:
                ytr = [_z2_label(r) for r in labels["Z2"]]
                y_t = [_z2_label(r) for r in yte["Z2"]]
            if len(set(ytr)) < 2 or not y_t:
                report[f"{fam}.{lv}"] = {"skip": "标签单一或测试池空"}
                continue
            X = np.array(Xtr[lv])
            X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
            nc = max(max(ytr), max(y_t)) + 1
            acc, acc_s = _ridge_probe(X, ytr, nc)
            Xt = np.array(Xte[lv])
            Xt = Xt / (np.linalg.norm(Xt, axis=1, keepdims=True) + 1e-8)
            Y = np.zeros((len(ytr), nc), np.float32)
            for i, c in enumerate(ytr):
                Y[i, c] = 1.0
            A = X.T @ X + 1.0 * np.eye(X.shape[1], dtype=np.float32)
            W = np.linalg.solve(A, X.T @ Y)
            pred = np.argmax(Xt @ W, axis=1)
            acc_ood = float((pred == np.array(y_t)).mean())
            report[f"{fam}.{lv}"] = {"iid_acc": round(acc, 3),
                                     "shuffled": round(acc_s, 3),
                                     "ood_comp_acc": round(acc_ood, 3),
                                     "n_train": len(ytr), "n_test": len(y_t)}
    return report


def _z2_label(rec: dict) -> int:
    fam = rec["family"]
    if fam == "T1":
        return int("gate_locked_until_switch" in rec["z_labels"]["Z2"])
    if fam == "T2":
        return int(len(rec["z_labels"]["Z2"].get("rules", [])) > 0)
    return int(len(rec["z_labels"]["Z2"].get("conds", [])) > 0)


# ----------------------------------------------------------------------------
# 主入口
# ----------------------------------------------------------------------------

def evaluate_checkpoint(ckpt_path: str, data_dir: str, out_json: str,
                        d=128, layers=2, ctx=384, batch_max=8):
    adapter = pick_vulkan_adapter()
    g = GpuKernels(adapter.request_device_sync())
    data = cpu_pilot and _load(data_dir)
    tok = data["tok"]
    recs = data["all"]
    train_recs = data["train"]

    z = np.load(ckpt_path)
    m = VkModel(g, len(tok.itos), d, layers, ctx)
    for nm in m.names:
        if nm in z:
            m.host_params[nm] = z[nm].astype(np.float32)
            g.dev.queue.write_buffer(m.wbuf[nm], 0,
                                     np.ascontiguousarray(m.host_params[nm]))
    ws = Workspace(g, m, batch_max)
    tr = VkTinyTrainer(m, ws, batch_max)

    # eval 分级抽样(preregistration 变更 2026-11-15):主检验切分全量;
    # 次要切分(ood_style/ood_len)按 template_id 分层取前半(生成序确定性)。
    # 直接取列表前半会因样本按族分块砍掉整族——必须分层。
    MINOR_SPLITS = {"ood_style", "ood_len"}

    def half_sample(pool):
        by_t = {}
        for r in pool:
            by_t.setdefault(r["template_id"], []).append(r)
        out = []
        for tid in sorted(by_t):
            grp = by_t[tid]
            out += grp[:max(len(grp) // 2, 1)]
        return out

    eval_splits = {}
    for sp in ("iid_val", "iid_test", "ood_comp", "ood_len", "ood_style",
               "ood_domain", "counterfactual"):
        pool = [r for r in recs if r["split_role"] == sp]
        if pool:
            eval_splits[sp] = half_sample(pool) if sp in MINOR_SPLITS else pool
    fam_train = {}
    for r in train_recs:
        fam_train.setdefault(r["family"], []).append(r)
    eval_splits["train_sample"] = [r for fam in ("T1", "T2", "T4")
                                   for r in fam_train[fam][:10]]

    cfg = argparse.Namespace(ctx=ctx, d=d)
    agg, detail = eval_splits_detailed(tr, eval_splits, tok, cfg, g)
    result = {
        "ckpt": ckpt_path, "eval": agg,
        "counterfactual": counterfactual_from_detail(detail),
        "probe": probe_three_levels(detail, eval_splits),
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def _load(data_dir):
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    tok = cpu_pilot.CharTok.build(recs)
    return {"tok": tok, "train": [r for r in recs if r["split_role"] == "train"],
            "all": recs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=384)
    args = ap.parse_args()
    r = evaluate_checkpoint(args.ckpt, args.data, args.out,
                            d=args.d, layers=args.layers, ctx=args.ctx)
    print(json.dumps(r["eval"], ensure_ascii=False, indent=2))
    print("counterfactual:", json.dumps(r["counterfactual"], ensure_ascii=False))
