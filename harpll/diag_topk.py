# -*- coding: utf-8 -*-
"""Top-k 覆盖率诊断:量化"搜索式推理(LeWM 式评分器+束搜索)的上限"。

定义:答案区逐位置,gold token 的 rank 是否 ≤ k。
  coverage(k) = P(rank(gold[i]) ≤ k | gold 前缀)  —— TF 前缀口径
这是 beam/CEM 类搜索能够成功的必要条件近似(序列级上界):
若逐位 coverage(32) 都只有 0.3,任何 beam 宽度都救不了;
若 coverage(32)=0.8+ 而 argmax 只有 0.2,搜索机制有巨大空间。

用法:
  python -m harpll.diag_topk --ckpt out/matrix_v1/seed20261113/B0/B0_vk.npz \
      --data out/pilot_v2 --splits ood_comp,iid_test
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from . import pilot as cpu_pilot
from .vk_pilot import GpuKernels, VkModel, Workspace, VkTinyTrainer, pick_vulkan_adapter
from .diag_d0 import infer_shape, _load

KS = (1, 4, 16, 64)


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

    out = {"ckpt": ckpt_path}
    for split in splits:
        recs = data["all_by_split"].get(split, [])
        fams = {}
        for i0 in range(0, len(recs), eval_batch):
            batch_recs = recs[i0:i0 + eval_batch]
            built = [cpu_pilot.build_seq(tok, r, "nl", False, 384)
                     for r in batch_recs]
            golds = [tok.encode(cpu_pilot.answer_text(r)) + [cpu_pilot.EOS]
                     for r in batch_recs]
            seq_lens = [len(b[0]) + len(gd) for b, gd in zip(built, golds)]
            Tc = max(seq_lens)
            ids_flat = []
            for b, gd in zip(built, golds):
                ids_flat += b[0] + gd + [0] * (Tc - len(b[0]) - len(gd))
            lg, _, _ = tr.forward(np.array(ids_flat, dtype=np.int32), Tc,
                                  len(batch_recs), save=False)
            logits = g.read(lg, len(batch_recs) * Tc * V).reshape(
                len(batch_recs) * Tc, V)
            for b, (bld, gd) in enumerate(zip(built, golds)):
                ap = bld[1]
                for i in range(len(gd)):
                    row = logits[b * Tc + ap + i]
                    # gold rank:比 gold logit 大的 token 数 +1
                    rank = int((row > row[gd[i]]).sum()) + 1
                    f = fams.setdefault(batch_recs[b]["family"],
                                        {f"top{k}": [] for k in KS})
                    for k in KS:
                        f[f"top{k}"].append(rank <= k)
        out[split] = {
            fam: {k: round(float(np.mean(v)), 3) for k, v in f.items()}
            for fam, f in sorted(fams.items())}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--data", default="out/pilot_v2")
    ap.add_argument("--splits", default="ood_comp,iid_test")
    args = ap.parse_args(argv)
    all_out = {}
    for p in args.ckpts.split(","):
        tag = p.replace("\\", "/").split("/")[-3:-1]
        r = diag_ckpt(p.strip(), args.data, args.splits.split(","))
        all_out["/".join(tag)] = r
        for split, fams in r.items():
            if not isinstance(fams, dict):
                continue
            for fam, cov in fams.items():
                print(f"{'/'.join(tag):>16} {split:>9} {fam}  "
                      + "  ".join(f"top{k}={cov[f'top{k}']:.2f}" for k in KS))
    os.makedirs("out/diag_d0", exist_ok=True)
    with open("out/diag_d0/topk.json", "w", encoding="utf-8") as f:
        json.dump(all_out, f, ensure_ascii=False, indent=2)
    print("→ out/diag_d0/topk.json")


if __name__ == "__main__":
    main()
