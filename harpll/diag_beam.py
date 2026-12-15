# -*- coding: utf-8 -*-
"""Beam search 诊断:LeWM 式"评分器+搜索"机制在我们任务上的直接实测(零训练)。

动机:diag_topk 显示 ood_comp 上 gold token 几乎总在 top-4/16 候选内(T1/T2
top4≈1.0,T4 top16≈1.0)——模型不是"算不出",是"argmax 选错但候选集里有"。
beam search = 序列级评分 + 候选存活,直接检验搜索机制能回收多少成功率。

协议:每样本贪心解码(基线)+ beam 解码(width=W,长度归一化排序),收集 top-W
完成序列,逐个 parse_answer+verify_answer(与 pilot 同款判分);
  greedy = argmax 序列 verify
  best-of-W = 任一 beam 候选 verify 通过
与 eval.json 的贪心数字应一致(同 checkpoint 同池)。

用法:
  python -m harpll.diag_beam --ckpts ... --width 8
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from . import pilot as cpu_pilot
from .vk_pilot import GpuKernels, VkModel, Workspace, VkTinyTrainer, pick_vulkan_adapter
from .diag_d0 import infer_shape, _load

MAX_STEPS = 40


def _logsoftmax(row):
    mx = float(np.max(row))
    e = np.exp(row - mx)
    return row - mx - math.log(float(e.sum()))


def greedy_decode_one(tr, g, prompt_ids, V):
    ids = list(prompt_ids)
    for _ in range(MAX_STEPS):
        Tc = len(ids)
        lg, _, _ = tr.forward(np.array(ids, dtype=np.int32), Tc, 1, save=False)
        logits = g.read(lg, Tc * V).reshape(Tc, V)
        nxt = int(np.argmax(logits[-1]))
        if nxt == cpu_pilot.EOS:
            break
        ids.append(nxt)
    return ids


def beam_decode_one(tr, g, prompt_ids, width, V, ctx=384):
    """单样本 beam 解码。返回 [(score_norm, ids)](含 EOS,分数降序)。"""
    hyps = [(0.0, list(prompt_ids))]
    finished = []
    for _ in range(MAX_STEPS):
        if not hyps:
            break
        rows = len(hyps)
        Tc = min(max(len(h[1]) for h in hyps), ctx)
        ids_flat = []
        for _, ids in hyps:
            ids_flat += ids + [0] * (Tc - len(ids))
        lg, _, _ = tr.forward(np.array(ids_flat, dtype=np.int32), Tc, rows,
                              save=False)
        logits = g.read(lg, rows * Tc * V).reshape(rows, Tc, V)
        cand = []
        for bi, (lp, ids) in enumerate(hyps):
            row = logits[bi, len(ids) - 1]
            lsm = _logsoftmax(row)
            top = np.argsort(lsm)[-(width * 2):]
            for tid in top:
                cand.append((lp + float(lsm[int(tid)]), ids + [int(tid)]))
        cand.sort(key=lambda x: -x[0])
        nxt = []
        for lp, ids in cand:
            if ids[-1] == cpu_pilot.EOS:
                finished.append((lp / len(ids), ids))
            elif len(nxt) < width and (lp, ids) not in nxt:
                nxt.append((lp, ids))
        hyps = nxt
        if len(finished) >= width * 3:
            break
    finished.sort(key=lambda x: -x[0])
    return finished[:width]


def run_ckpt(ckpt_path, data_dir, width):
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
    ws = Workspace(g, m, 64)
    tr = VkTinyTrainer(m, ws, 64)
    V = len(tok.itos)

    recs = data["all_by_split"].get("ood_comp", [])
    fams = {}
    for r in recs:
        built = cpu_pilot.build_seq(tok, r, "nl", False, 384 - MAX_STEPS)
        prompt = built[0]
        # 贪心基线
        g_ids = greedy_decode_one(tr, g, prompt, V)
        g_txt = tok.decode([i for i in g_ids[len(prompt):]])
        g_ok = cpu_pilot.verify_answer(r, cpu_pilot.parse_answer(r["family"], g_txt))
        # beam
        cands = beam_decode_one(tr, g, prompt, width, V)
        ok_any = False
        for _, ids in cands:
            text = tok.decode(ids[len(prompt):])
            if cpu_pilot.verify_answer(r, cpu_pilot.parse_answer(r["family"], text)):
                ok_any = True
                break
        f = fams.setdefault(r["family"], {"n": 0, "greedy": 0, "any": 0})
        f["n"] += 1
        f["greedy"] += int(g_ok)
        f["any"] += int(ok_any)
    return {fam: {"n": f["n"], "greedy": round(f["greedy"] / f["n"], 3),
                  f"best_of_beam{width}": round(f["any"] / f["n"], 3)}
            for fam, f in sorted(fams.items())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--width", type=int, default=8)
    args = ap.parse_args(argv)
    out = {}
    for p in args.ckpts.split(","):
        tag = "/".join(p.replace("\\", "/").split("/")[-3:-1])
        print(f"[beam{args.width}] {p} ...")
        out[tag] = run_ckpt(p.strip(), args.data, args.width)
        print(f"  {tag}: {json.dumps(out[tag])}")
    os.makedirs("out/diag_d0", exist_ok=True)
    with open(f"out/diag_d0/beam{args.width}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"== 三种子平均(ood_comp),beam width={args.width}:")
    for fam in ("T1", "T2", "T4"):
        g = [out[t][fam]["greedy"] for t in out]
        b = [out[t][fam][f"best_of_beam{args.width}"] for t in out]
        print(f"  {fam}: greedy={np.mean(g):.3f}  best_of_beam{args.width}={np.mean(b):.3f}")


if __name__ == "__main__":
    main()
