# -*- coding: utf-8 -*-
"""多种子实验矩阵编排器(预注册实验的执行层)。

规范依据:§9.2(≥3 配对种子)、§7(评测一次性)、C2(compute-matched)。
- 同一种子跨条件配对:同 init 数据顺序(seed 决定 rng)✓ 由 train_cond 保证
- 断点续跑:已存在 eval.json 的 (seed, cond) 跳过
- C2 = NTP 延长训练(c2_factor × epochs),总计算量对齐 JEPA 条件的额外前向开销
- 跑完自动调用 aggregate 出统计报告

用法:
  python -m harpll.run_matrix --data out/pilot_v2 --out out/matrix_v1 \
      --conditions B0,B1,B2,B3,C1,C2 --seeds 20261113,20261114,20261115 \
      --epochs 30 --batch 8 --lr 1e-4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from . import vk_pilot, vk_eval, curriculum as curr
from .vk_pilot import (GpuKernels, VkModel, Workspace, VkTinyTrainer,
                       pick_vulkan_adapter, szbuf, cdiv)

# C2 计算量因子:B3 每步额外前向(pair 1× + sheet 3×~0.6)≈ 1.74 × B0
C2_FACTOR = 1.74

# v3 条件映射(ALGORITHM-DIRECTIONS-v1 §8):base=架构语义,开关=训练期组件。
# B0c = D1 课程 NTP;C2c = 课程 NTP compute-matched;B3c = B3+课程+D3+D4a+D5。
# v1 条件名(B0/B1/B2/B3/C1/C2)行为不变。
COND_MAP = {
    "B0c": {"base": "B0", "curriculum": True},
    "C2c": {"base": "B0", "curriculum": True, "c2": True},
    "B3c": {"base": "B3", "curriculum": True, "repa": True, "orth": True,
            "num": True},
}


def run_one(seed: int, cond: str, data: dict, cfg, g):
    """训练+评测单个 (seed, cond),返回 eval 结果 dict。"""
    tok = data["tok"]
    train_recs = data["train"]
    recs = data["all"]

    spec = COND_MAP.get(cond, {"base": cond})
    base = spec.get("base", cond)
    out_dir = os.path.join(cfg.out, f"seed{seed}", cond)
    os.makedirs(out_dir, exist_ok=True)
    eval_json = os.path.join(out_dir, "eval.json")
    if os.path.exists(eval_json):
        print(f"[matrix] {cond}@seed{seed} 已完成,跳过")
        return json.load(open(eval_json, encoding="utf-8"))

    # 注意:不突变 cfg——main 循环复用同一 Namespace,改 cfg.out 会让后续
    # 条件的 out_dir 嵌套进上一条件目录,load_matrix 扫不到
    epochs = cfg.epochs
    if spec.get("c2") or cond == "C2":
        # compute-matched:NTP 训练延长到 JEPA 条件的总计算量
        epochs = int(math.ceil(cfg.epochs * C2_FACTOR))
        base = "B0"  # C2/C2c = NTP 架构,只是训练更久
    cond_arch = base  # 分支键:决定损失分支/预测头(与 checkpoint 命名解耦)
    train_recs_ = train_recs

    m = VkModel(g, len(tok.itos), cfg.d, cfg.layers, cfg.ctx)
    ws = Workspace(g, m, cfg.batch)
    tr = VkTinyTrainer(m, ws, cfg.batch)

    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    from harpll.vk_pilot import NPred
    preds = {"B1": 1, "C1": 1, "B2": 1, "B3": 3}.get(cond_arch)
    preds = [NPred(cfg.d, nprng) for _ in range(preds or 0)]
    # v3 组件头(训练期专用,推理丢弃;host 侧参数+AdamW)
    align = curr.LayerAlign(cfg.d, nprng) if spec.get("repa") else None
    numhead = curr.NumHead(cfg.d, 10, nprng) if spec.get("num") else None

    import math as _math
    log, collapse = [], {}
    step = 0
    t0 = time.time()
    early_stop = False
    dh_max = 0.0  # 哨兵:JEPA 条件的 dh_seed 必须非零(8 号 bug:dh_i 漏累进,B2 悄悄退化成 B0)
    l2_max = 0.0  # D3 梯度到达性哨兵
    num_max = 0.0  # D5 梯度到达性哨兵
    for ep in range(epochs):
        p_prim = curr.prim_prob(ep, epochs) if spec.get("curriculum") else 0.0
        order = list(range(len(train_recs_)))
        rng.shuffle(order)
        for i in range(0, len(order), cfg.batch):
            recs_b = [train_recs_[k] for k in order[i:i + cfg.batch]]
            views = [rng.choice(vk_pilot.VIEWS) for _ in recs_b]
            # D1 课程:primitive 行只改 NTP 目标(gold 首段);JEPA 目标仍用全量 recs_b
            ntp_recs = ([curr.primitive_rec(r) if rng.random() < p_prim else r
                         for r in recs_b] if p_prim > 0 else recs_b)
            jloss = 0.0
            extra_loss = 0.0  # D3/D5 的 λ 内嵌项(不乘 cfg.lam,单独记账)
            layer_seeds = None
            dh_seed = None
            step += 1
            tr.cur_step = step

            # no-grad 目标前向(先于主前向,避免工作区覆盖)
            if cond_arch in ("B1", "C1"):
                if cond_arch == "B1":
                    pair_recs = recs_b
                    pair_views = [rng.choice([v2 for v2 in vk_pilot.VIEWS
                                              if v2 != v]) for v in views]
                else:
                    pair_views = [rng.choice(vk_pilot.VIEWS) for _ in recs_b]
                    pair_recs = [rng.choice(
                        [x for x in train_recs_
                         if x["family"] == r["family"]
                         and x["sample_id"] != r["sample_id"]] or [r])
                        for r in recs_b]
                pids, pT, ppos = vk_pilot.make_nobatch(tok, pair_recs,
                                                       pair_views, cfg.ctx)
                _, _, pxf = tr.forward(pids, pT, len(recs_b), save=False)
                repr_j = vk_pilot.repr_rows(g, pxf, ppos, pT, len(recs_b), cfg.d)
            elif cond_arch in ("B2", "B3"):
                tgts = []
                for lv in ("Z1", "Z2", "Z3"):
                    sids, sT, spos = vk_pilot.make_sheet_batch(tok, recs_b,
                                                               cfg.ctx, lv)
                    _, _, sxf = tr.forward(sids, sT, len(recs_b), save=False)
                    tgts.append(vk_pilot.repr_rows(g, sxf, spos, sT,
                                                   len(recs_b), cfg.d))

            ids, T, ans_pos, tgt_lens = vk_pilot.make_batch(tok, ntp_recs,
                                                            views, cfg.ctx)
            Bn = len(recs_b)
            rows_n = Bn * T
            logits_buf, acts, xf = tr.forward(ids, T, Bn, save=True)
            logits_np = g.read(logits_buf, rows_n * len(tok.itos)).reshape(
                rows_n, len(tok.itos))
            loss_ntp, dlog = vk_pilot.ce_host(logits_np, np.array(ids), ans_pos,
                                              tgt_lens, len(tok.itos))
            # repr 冻结表征:JEPA 条件每步要,B0/C2 每 50 步算一次坍塌观测(read 省预算)
            need_repr = cond_arch not in ("B0", "C2") or step % 50 == 1
            repr_i = vk_pilot.repr_rows(g, xf, ans_pos, T, Bn, cfg.d) if need_repr else None

            if cond_arch in ("B1", "C1"):
                z = preds[0].forward(repr_i)
                jloss, dz = vk_pilot.jepa_loss_grad(z, repr_j)
                dh_i, pgrads = preds[0].backward(dz)
                preds[0].adamw(pgrads, step, cfg.lr)
                dh_seed = cfg.lam * dh_i
                collapse = vk_pilot.collapse_stats_np(repr_i) if repr_i is not None else {}
            elif cond_arch in ("B2", "B3"):
                total = 0.0
                dh_acc = np.zeros_like(repr_i)
                if cond_arch == "B2":
                    z = preds[0].forward(repr_i)
                    dz_acc = np.zeros_like(z)
                    for k in range(3):
                        jl, dzk = vk_pilot.jepa_loss_grad(z, tgts[k])
                        total += jl
                        dz_acc += dzk
                    jloss = total / 3
                    dh_i, pgrads = preds[0].backward(dz_acc / 3)
                    preds[0].adamw(pgrads, step, cfg.lr)
                    dh_acc += dh_i  # 8 号 bug 修复:此前 dh_i 未累进 dh_acc,B2 的
                    # dh_seed 恒为 0 → 编码器从未收到 JEPA 梯度(B2≡B0 逐位)
                else:
                    # B3 专属头;B3c 追加 D4a 层级正交罚(先算全部 z 再合成梯度)
                    zs = [preds[k].forward(repr_i) for k in range(3)]
                    dzs = []
                    for k in range(3):
                        jl, dzk = vk_pilot.jepa_loss_grad(zs[k], tgts[k])
                        total += jl
                        dzs.append(dzk)
                    jloss = total / 3
                    if spec.get("orth"):
                        lo, do = curr.orth_penalty_grad(zs, cfg.lam_orth)
                        jloss += lo
                        dzs = [d + ddo for d, ddo in zip(dzs, do)]
                    for k in range(3):
                        dhi, pg = preds[k].backward(dzs[k])
                        preds[k].adamw(pg, step, cfg.lr)
                        dh_acc += dhi
                dh_seed = cfg.lam * dh_acc
                if spec.get("num"):
                    # D5 数值绑定头:CE 预测 Z1 桶,梯度并入 dh_seed(答案位→编码器)
                    y = curr.num_labels(ntp_recs)
                    numhead.forward(repr_i)
                    ln_loss, dlog_num = numhead.loss_grad(y)
                    extra_loss += cfg.lam_num * ln_loss
                    dh_num, pg_num = numhead.backward_to_repr(dlog_num)
                    numhead.update(pg_num, step, cfg.lr)
                    dh_num = (cfg.lam_num * dh_num).astype(np.float32)
                    num_max = max(num_max, float(np.abs(dh_num).max()))
                    dh_seed = dh_seed + dh_num
                if spec.get("repa"):
                    # D3 多层对齐:第 repa_layer 层输出经 P_l 对齐同 JEPA 目标;
                    # 梯度经 backward(layer_seeds=...) 注入(不穿过更高层)
                    l_seed = min(cfg.repa_layer, cfg.layers - 1)
                    h2_src = acts[f"L{l_seed + 1}"]["x_in"] \
                        if l_seed + 1 < cfg.layers else acts["x_last"]
                    rows_l = [b * T + ans_pos[b] for b in range(Bn)]
                    h2_rows = g.read(h2_src, rows_n * cfg.d).reshape(
                        rows_n, cfg.d)[rows_l]
                    z_l = align.forward(h2_rows)
                    jl_l, dz_l = 0.0, np.zeros_like(z_l)
                    for k in range(3):
                        jlk, dzk_l = vk_pilot.jepa_loss_grad(z_l, tgts[k])
                        jl_l += jlk
                        dz_l += dzk_l
                    extra_loss += cfg.lam_repa * jl_l / 3
                    dh_l2, dP = align.backward(dz_l / 3)
                    align.update(dP, step, cfg.lr)
                    dh_l2 = (cfg.lam_repa * dh_l2).astype(np.float32)
                    l2_max = max(l2_max, float(np.abs(dh_l2).max()))
                    layer_seeds = {l_seed: dh_l2}
            if dh_seed is not None:
                dh_max = max(dh_max, float(np.abs(dh_seed).max()))
                collapse = vk_pilot.collapse_stats_np(repr_i) if repr_i is not None else {}

            loss_total = loss_ntp + cfg.lam * jloss + extra_loss
            if not math.isfinite(loss_total):
                raise RuntimeError(f"NaN@seed{seed}/cond{cond}/step{step}")
            tr.backward(acts, dlog, rows_n, T, Bn,
                        dh_seed=dh_seed, seed_rows=ans_pos,
                        layer_seeds=layer_seeds)
            # dEmb 全 GPU:onehot(ids)ᵀ @ dx0(row 升序累加,与 np.add.at 逐位一致)
            if not hasattr(tr, "oh_buf") or tr.oh_buf.size < rows_n * len(tok.itos):
                tr.oh_buf = g.buf(nbytes=rows_n * len(tok.itos) * 4)
            g.run("onehot", [tr.last_ids_buf, tr.oh_buf,
                             szbuf(rows_n, len(tok.itos))],
                  (cdiv(rows_n * len(tok.itos), 64),))
            g.run("matmul_t", [tr.oh_buf, tr.last_dx_buf, m.gbuf["emb"],
                               szbuf(len(tok.itos), rows_n, cfg.d)],
                  (cdiv(cfg.d, 16), cdiv(len(tok.itos), 16)))
            m.clip_grads(1.0)
            lr_now = lr_eff(cfg, step)
            m.adamw_gpu(step, lr_now)
            log.append({"step": step, "loss": round(loss_total, 4),
                        "jepa": round(jloss, 4), "extra": round(extra_loss, 4)})

        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            tail = log[-30:]
            print(f"  [{cond}@{seed}] ep{ep + 1}/{epochs} "
                  f"loss={np.mean([x['loss'] for x in tail]):.3f} "
                  f"({time.time() - t0:.0f}s)")

    # 8 号 bug 哨兵:有预测头的条件(JEPA 系)整个训练期 dh_seed 必须出现过非零;
    # v3 组件各有独立哨兵(梯度到达性验证——任一组件全程为零即 raise)
    if preds and dh_max == 0.0:
        raise RuntimeError(f"JEPA 梯度哨兵触发@{cond}@seed{seed}: dh_seed 全程为零,编码器未被更新")
    if align is not None and l2_max == 0.0:
        raise RuntimeError(f"D3 梯度哨兵触发@{cond}@seed{seed}: 层对齐种子全程为零")
    if numhead is not None and num_max == 0.0:
        raise RuntimeError(f"D5 梯度哨兵触发@{cond}@seed{seed}: 数值绑定头种子全程为零")
    grad_sentinel = {"dh_max": dh_max, "l2_max": l2_max, "num_max": num_max}

    # 保存前把 GPU 训练后的权重回读到 host(否则存的是初始随机权重)
    m.sync_host()
    ck = {nm: m.host_params[nm] for nm in m.names}
    ck_path = os.path.join(out_dir, f"{cond}_vk.npz")
    np.savez(ck_path, **ck, **{f"pred{k}_{j}": v for k, pr in enumerate(preds)
                               for j, v in enumerate([pr.W1, pr.b1, pr.W2, pr.b2])})

    # checkpoint 有效性回归检查:初始权重确定 rng=1234,任何参数仍等于初始值
    # 都说明训练成果没进存盘(曾发生:adamw_gpu 只更新 wbuf,host_params 停在初始值)
    zz = np.load(ck_path)
    m0 = VkModel(g, len(tok.itos), cfg.d, cfg.layers, cfg.ctx)
    stale = [nm for nm in m0.names
             if np.array_equal(zz[nm], m0.host_params[nm])]
    if stale:
        raise RuntimeError(f"checkpoint 含未训练参数(=初始权重): {stale}")
    with open(os.path.join(out_dir, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"log_tail": log[-100:], "collapse": collapse,
                   "steps": step, "epochs": epochs, "seed": seed,
                   "train_sec": round(time.time() - t0, 1),
                   "grad_sentinel": grad_sentinel,
                   "spec": {k: v for k, v in spec.items()}},
                  f, ensure_ascii=False, indent=2)

    # 独立评测(冻结切分);lr 探针等场景可 --no-eval 跳过
    if getattr(cfg, "no_eval", False):
        print(f"[matrix] {cond}@{seed} 训练完成(跳过评测)")
        return {"ckpt": ck_path, "train_log": None}
    ev = vk_eval.evaluate_checkpoint(ck_path, cfg.data, eval_json,
                                     d=cfg.d, layers=cfg.layers, ctx=cfg.ctx)
    print(f"[matrix] {cond}@{seed} eval 完成 → {eval_json}")
    return ev


def lr_eff(cfg, step):
    return cfg.lr * min(1.0, step / 100.0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--out", default="out/matrix_v1")
    ap.add_argument("--conditions", default="B0,B1,B2,B3,C1,C2")
    ap.add_argument("--seeds", default="20261113,20261114,20261115")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--lam-repa", type=float, default=0.5,
                    help="D3 多层对齐权重(REPA 式)")
    ap.add_argument("--repa-layer", type=int, default=2,
                    help="D3 对齐的层号(该层输出接投影头)")
    ap.add_argument("--lam-orth", type=float, default=0.1,
                    help="D4a 层级正交罚权重")
    ap.add_argument("--lam-num", type=float, default=0.1,
                    help="D5 数值绑定头权重")
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--host-opt", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    cfg = ap.parse_args(argv)
    cfg.data = cfg.data
    os.makedirs(cfg.out, exist_ok=True)

    adapter = pick_vulkan_adapter()
    g = GpuKernels(adapter.request_device_sync())
    data = vk_eval._load(cfg.data)

    matrix = {}
    for seed_s in cfg.seeds.split(","):
        seed = int(seed_s)
        for cond in cfg.conditions.split(","):
            ev = run_one(seed, cond, data, cfg, g)
            matrix[f"{cond}@{seed}"] = ev

    with open(os.path.join(cfg.out, "matrix_raw.json"), "w", encoding="utf-8") as f:
        json.dump(matrix, f, ensure_ascii=False, indent=2)
    print(f"矩阵完成 → {os.path.join(cfg.out, 'matrix_raw.json')}")
    print("下一步: python -m harpll.aggregate --matrix out/matrix_v1")


if __name__ == "__main__":
    main()
