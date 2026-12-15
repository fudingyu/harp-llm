# -*- coding: utf-8 -*-
"""看 B0 实际生成 vs gold:诊断全 0 成功率卡在哪一层(格式/数值/复读)。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

os.environ.setdefault("WGPU_BACKEND_TYPE", "vulkan")

from harpll import pilot as cpu_pilot
from harpll.vk_pilot import (GpuKernels, pick_vulkan_adapter, VkModel,
                             Workspace, VkTinyTrainer, repr_rows)
from harpll import vk_eval

CKPT = "out/matrix_v1/seed20261113/B0/B0_vk.npz"
D, L, CTX = 256, 4, 384

g = GpuKernels(pick_vulkan_adapter().request_device_sync())
data = vk_eval._load("out/pilot_v2")
tok = data["tok"]

z = np.load(CKPT)
m = VkModel(g, len(tok.itos), D, L, CTX)
for nm in m.names:
    if nm in z:
        m.host_params[nm] = z[nm].astype(np.float32)
        g.dev.queue.write_buffer(m.wbuf[nm], 0, np.ascontiguousarray(m.host_params[nm]))
ws = Workspace(g, m, 1)
tr = VkTinyTrainer(m, ws, 1)

pool = {}
for r in data["all"]:
    pool.setdefault(r["split_role"], []).append(r)

for split in ("train_sample", "iid_test", "ood_comp"):
    src = pool.get(split) or []
    recs = {fam: [r for r in src if r["family"] == fam][:2]
            for fam in ("T1", "T2", "T4")}
    for fam, rs in recs.items():
        for r in rs:
            built = cpu_pilot.build_seq(tok, r, "nl", False, CTX - 40)
            ids = list(built[0])
            gen = []
            for _ in range(40):
                cur = ids + gen
                while len(cur) > CTX:
                    cur = [cur[0]] + cur[1:]
                lg, _, _ = tr.forward(np.array(cur, dtype=np.int32), len(cur), 1, save=False)
                row = g.read(lg, len(cur) * len(tok.itos)).reshape(len(cur), len(tok.itos))[-1]
                nxt = int(np.argmax(row))
                gen.append(nxt)
                if nxt == cpu_pilot.EOS:
                    break
            text = tok.decode(gen)
            cand = cpu_pilot.parse_answer(fam, text)
            ok = cpu_pilot.verify_answer(r, cand)
            gold = r.get("answer", r.get("meta", {}).get("answer"))
            print(f"[{split}/{fam}] ok={ok}")
            print(f"  gen   : {text!r}")
            print(f"  parsed: {cand!r}   gold: {gold!r}")
