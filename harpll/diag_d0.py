# -*- coding: utf-8 -*-
"""D0 滚动 teacher-forcing 诊断:把"TF 86.4% vs 贪心 5%"拆成曝光偏差 vs 纯容量。

定义(ALGORITHM-DIRECTIONS-v1 §1):
  roll_acc(i) = P(argmax(logits[i]) == gold[i] | 前缀 = 自己贪心生成到 i 的自由前缀)
  tf_acc(i)   = P(argmax(logits[i]) == gold[i] | 前缀 = gold)

判读规则:
  - roll_acc 随 i 快速衰减且显著低于 tf_acc → 曝光偏差成分大 → D2(调度采样)优先
  - roll_acc ≈ tf_acc 且都停在 ~86% → 纯容量 → D1(分技能课程)优先
  - 早期 EOS 率 / 首错位置直方图是辅助证据

纯评测端:只加载 checkpoint 做前向,零训练改动。
用法:
  python -m harpll.diag_d0 --ckpts out/matrix_v1/seed20261113/B0/B0_vk.npz \
      --data out/pilot_v2 --out out/diag_d0/seed20261113_B0.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from . import pilot as cpu_pilot
from .vk_pilot import (GpuKernels, VkModel, Workspace, VkTinyTrainer,
                       pick_vulkan_adapter)

MAX_GEN = 40


def infer_shape(z) -> tuple:
    d = z["emb"].shape[1]
    layers = 1 + max(int(k[1:k.index(".")]) for k in z.files
                     if k.startswith("L") and "." in k)
    return d, layers


def _agg_family(hits_tf: list, hits_roll: list, gold_lens: list,
                eos_pos: list) -> dict:
    """hits_*: 每样本 bool list(长度=min(gold_len, MAX_GEN));roll 在模型
    提前 EOS 后的位置无预测(截断)。eos_pos: 提前 EOS 位置(未提前= None)。"""
    n = len(gold_lens)
    maxlen = max((len(h) for h in hits_tf), default=0)
    curve_tf, curve_roll, n_pos = [], [], []
    for i in range(maxlen):
        tf_i = [h[i] for h in hits_tf if len(h) > i]
        ro_i = [h[i] for h in hits_roll if len(h) > i]
        n_pos.append(len(tf_i))
        curve_tf.append(round(float(np.mean(tf_i)), 3) if tf_i else None)
        curve_roll.append(round(float(np.mean(ro_i)), 3) if ro_i else None)
    tf_all = [h for h in hits_tf for h in h]
    ro_all = [h for h in hits_roll for h in h]
    first_miss, first_miss_list = {}, []
    for h in hits_roll:
        miss = next((j for j, v in enumerate(h) if not v), None)
        if miss is not None:
            first_miss[miss] = first_miss.get(miss, 0) + 1
            first_miss_list.append(miss)
    early = sum(1 for e, gl in zip(eos_pos, gold_lens)
                if e is not None and e < gl)
    return {
        "n": n,
        "gold_len_mean": round(float(np.mean(gold_lens)), 1),
        "token_acc_tf": round(float(np.mean(tf_all)), 4) if tf_all else None,
        "token_acc_roll": round(float(np.mean(ro_all)), 4) if ro_all else None,
        "curve_tf": curve_tf, "curve_roll": curve_roll, "n_with_pos": n_pos,
        "first_miss_hist": {str(k): v for k, v in sorted(first_miss.items())},
        "first_miss_median": (int(np.median(first_miss_list))
                              if first_miss_list else None),
        "early_stop_rate": round(early / n, 3) if n else None,
        "prefix_exact_rate": round(float(np.mean(
            [all(h) for h in hits_roll])), 4) if hits_roll else None,
    }


def diag_ckpt(ckpt_path: str, data_dir: str, splits, eval_batch=8) -> dict:
    adapter = pick_vulkan_adapter()
    g = GpuKernels(adapter.request_device_sync())
    data = _load(data_dir)
    tok = data["tok"]
    z = np.load(ckpt_path)
    d, layers = infer_shape(z)
    m = VkModel(g, len(tok.itos), d, layers, 384)
    for nm in m.names:
        if nm in z:
            m.host_params[nm] = z[nm].astype(np.float32)
            g.dev.queue.write_buffer(m.wbuf[nm], 0,
                                     np.ascontiguousarray(m.host_params[nm]))
    ws = Workspace(g, m, eval_batch)
    tr = VkTinyTrainer(m, ws, eval_batch)
    V = len(tok.itos)

    out = {"ckpt": ckpt_path, "d": d, "layers": layers}
    for split in splits:
        recs = data["all_by_split"].get(split, [])
        fams = {}
        for i0 in range(0, len(recs), eval_batch):
            batch_recs = recs[i0:i0 + eval_batch]
            Bn = len(batch_recs)
            built = [cpu_pilot.build_seq(tok, r, "nl", False, 384 - MAX_GEN)
                     for r in batch_recs]
            prompts = [list(b[0]) for b in built]
            golds = [tok.encode(cpu_pilot.answer_text(r)) + [cpu_pilot.EOS]
                     for r in batch_recs]

            # ---- roll 轨迹:贪心生成,逐步记录与 gold 的逐位命中 ----
            gen = [[] for _ in range(Bn)]
            alive = [True] * Bn
            eos_pos = [None] * Bn
            roll_hits = [[] for _ in range(Bn)]
            n_steps = max(len(gd) for gd in golds)
            for step in range(n_steps):
                cur_lens = [len(p) + len(g_) for p, g_ in zip(prompts, gen)]
                Tc = max(cur_lens)
                ids_flat = []
                for p, g_ in zip(prompts, gen):
                    ids_flat += p + g_ + [0] * (Tc - len(p) - len(g_))
                lg, _, _ = tr.forward(np.array(ids_flat, dtype=np.int32),
                                      Tc, Bn, save=False)
                logits = g.read(lg, Bn * Tc * V).reshape(Bn * Tc, V)
                for b in range(Bn):
                    if not alive[b] or step >= len(golds[b]):
                        continue
                    nxt = int(np.argmax(logits[b * Tc + cur_lens[b] - 1]))
                    gen[b].append(nxt)
                    roll_hits[b].append(nxt == golds[b][step])
                    if nxt == cpu_pilot.EOS:
                        alive[b] = False
                        eos_pos[b] = step
                if not any(alive):
                    break
            for b in range(Bn):
                roll_hits[b] = roll_hits[b][:len(golds[b])]
                # 模型半路死(EOS)后剩余 gold 位无预测 → 截断 hits(agg 里按位忽略)

            # ---- TF 轨迹:一次前向,gold 前缀下逐位命中 ----
            tf_hits = [[] for _ in range(Bn)]
            seq_lens = [len(p) + len(gd) for p, gd in zip(prompts, golds)]
            Tc = max(seq_lens)
            ids_flat = []
            for p, gd in zip(prompts, golds):
                ids_flat += p + gd + [0] * (Tc - len(p) - len(gd))
            lg, _, _ = tr.forward(np.array(ids_flat, dtype=np.int32),
                                  Tc, Bn, save=False)
            logits = g.read(lg, Bn * Tc * V).reshape(Bn * Tc, V)
            for b in range(Bn):
                ap = built[b][1]  # <ans> 行下标;预测 gold[i] 的行 = ap + i
                for i in range(len(golds[b])):
                    row = b * Tc + ap + i
                    tf_hits[b].append(int(np.argmax(logits[row])) == golds[b][i])

            for b, r in enumerate(batch_recs):
                f = fams.setdefault(r["family"], {
                    "tf": [], "roll": [], "gold_len": [], "eos": []})
                f["tf"].append(tf_hits[b])
                f["roll"].append(roll_hits[b])
                f["gold_len"].append(len(golds[b]))
                f["eos"].append(eos_pos[b])

        out[split] = {fam: _agg_family(f["tf"], f["roll"], f["gold_len"],
                                       f["eos"])
                      for fam, f in sorted(fams.items())}
    return out


def _load(data_dir):
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    tok = cpu_pilot.CharTok.build(recs)
    by_split = {}
    for r in recs:
        by_split.setdefault(r["split_role"], []).append(r)
    return {"tok": tok, "all_by_split": by_split}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True, help="逗号分隔 checkpoint 路径")
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="ood_comp,iid_test")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args(argv)

    result = {}
    for p in args.ckpts.split(","):
        p = p.strip()
        tag = p.replace("\\", "/").split("/")[-3:-1]  # seedX/cond
        print(f"[diag_d0] {p} ...")
        result["/".join(tag)] = diag_ckpt(p, args.data,
                                          args.splits.split(","), args.batch)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"→ {args.out}")

    # 摘要表
    for tag, sp in result.items():
        for split, fams in sp.items():
            if not isinstance(fams, dict):
                continue
            for fam, a in fams.items():
                if not isinstance(a, dict) or a.get("token_acc_tf") is None:
                    continue
                print(f"{tag:>14} {split:>9} {fam}  "
                      f"TF={a['token_acc_tf']:.3f} roll={a['token_acc_roll']:.3f} "
                      f"首错位={a['first_miss_median']} 早停率={a['early_stop_rate']} "
                      f"逐位全对率={a['prefix_exact_rate']}")


if __name__ == "__main__":
    main()
