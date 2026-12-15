# -*- coding: utf-8 -*-
"""primitive 容量墙判据测量(PREG-v2 §⑤ 判据 1)。

判据:训练后模型在 primitive 验证池(train 派生、固定抽样 60 条 × 4 视角)上的
TF 字符命中率 <80% ⇒ "2.78M 连单 op 都学不稳 = 容量墙"。
TF 口径 = diag_d0 的 tf_acc(逐位 argmax==gold,gold 前缀),与训练解耦。

用法:
  python -m harpll.diag_prim --ckpt out/matrix_v3/seed20261113/B0c/B0c_vk.npz \
      --data out/pilot_v2
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from . import pilot as cpu_pilot
from . import curriculum as curr
from .vk_pilot import (GpuKernels, VkModel, Workspace, VkTinyTrainer,
                       pick_vulkan_adapter, VIEWS)
from .diag_d0 import infer_shape


def measure(ckpt_path: str, data_dir: str, n_pool=60, seed=20261113, batch=8):
    adapter = pick_vulkan_adapter()
    g = GpuKernels(adapter.request_device_sync())
    recs = [json.loads(l) for l in
            open(os.path.join(data_dir, "samples.jsonl"), encoding="utf-8")]
    tok = cpu_pilot.CharTok.build(recs)
    train = [r for r in recs if r["split_role"] == "train"]

    # 固定抽样:每族 20 条(分层),派生 primitive
    rng = np.random.default_rng(seed)
    pool = []
    for fam in ("T1", "T2", "T4"):
        idx = [r for r in train if r["family"] == fam]
        pool += [curr.primitive_rec(idx[i]) for i in
                 rng.choice(len(idx), size=n_pool // 3, replace=False)]
    # 4 视角 × 60 条 = 240 行(训练采样是随机视角,判据按全视角平均取保守值)
    rows = []
    for r in pool:
        for v in VIEWS:
            rows.append((r, v))

    z = np.load(ckpt_path)
    d, layers = infer_shape(z)
    m = VkModel(g, len(tok.itos), d, layers, 384)
    for nm in m.names:
        if nm in z:
            m.host_params[nm] = z[nm].astype(np.float32)
            g.dev.queue.write_buffer(m.wbuf[nm], 0,
                                     np.ascontiguousarray(m.host_params[nm]))
    ws = Workspace(g, m, batch)
    tr = VkTinyTrainer(m, ws, batch)
    V = len(tok.itos)

    hits_all, per_fam = [], {}
    for i0 in range(0, len(rows), batch):
        chunk = rows[i0:i0 + batch]
        built = [cpu_pilot.build_seq(tok, r, v, False, 384) for r, v in chunk]
        golds = [tok.encode(cpu_pilot.answer_text(r)) + [cpu_pilot.EOS]
                 for r, _ in chunk]
        seq_lens = [len(b[0]) + len(gd) for b, gd in zip(built, golds)]
        Tc = max(seq_lens)
        ids_flat = []
        for b, gd in zip(built, golds):
            ids_flat += b[0] + gd + [0] * (Tc - len(b[0]) - len(gd))
        lg, _, _ = tr.forward(np.array(ids_flat, dtype=np.int32), Tc,
                              len(chunk), save=False)
        logits = g.read(lg, len(chunk) * Tc * V).reshape(len(chunk) * Tc, V)
        for b, (bld, gd) in enumerate(zip(built, golds)):
            ap = bld[1]
            hs = [int(np.argmax(logits[b * Tc + ap + i])) == gd[i]
                  for i in range(len(gd))]
            hits_all += hs
            f = per_fam.setdefault(chunk[b][0]["family"], [])
            f += hs
    out = {
        "ckpt": ckpt_path, "n_rows": len(rows),
        "prim_tf_acc": round(float(np.mean(hits_all)), 4),
        "per_family": {k: round(float(np.mean(v)), 4)
                       for k, v in sorted(per_fam.items())},
        "判据": "prim_tf_acc < 0.80 ⇒ 容量墙(判负)",
        "verdict": "容量墙" if float(np.mean(hits_all)) < 0.80 else "通过",
    }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="out/pilot_v2")
    args = ap.parse_args(argv)
    r = measure(args.ckpt, args.data)
    print(json.dumps(r, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
