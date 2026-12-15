# -*- coding: utf-8 -*-
"""0b Stage A 选优：读 sweep_*.json，按 pass@32 选最优配置，写 BEST.sh。"""
import json
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else "out_wiseft"


def p32(fn):
    d = json.load(open(os.path.join(D, fn), encoding="utf-8"))
    return d["pools"]["ood_len"]["pass_at_k"]["32"]


base = p32("sweep_base_s15.json")
rows = []
for fn in sorted(os.listdir(D)):
    if fn.startswith("sweep_") and fn.endswith(".json") and "base" not in fn:
        rows.append((fn[6:-5], p32(fn)))
rows.sort(key=lambda x: -x[1])
best_name, best_p = rows[0]
delta = best_p - base
print(f"[pick] baseline(s15) pass@32={base:.4f}")
for n, p in rows:
    print(f"[pick] {n}: pass@32={p:.4f} delta={p-base:+.4f}")
print(f"[pick] BEST={best_name} p={best_p:.4f} delta={delta:+.4f}")

kind = "scale" if best_name.startswith("s") else "interp"
line = f"BEST_NAME={best_name}\nBEST_KIND={kind}\n"
if kind == "interp":
    # e{E}a{AA}
    e = best_name[1:best_name.index("a")]
    a = best_name[best_name.index("a") + 1:]
    line += f"BEST_EARLY={e}\nBEST_ALPHA=0.{a}\nBEST_SCALE=0\n"
    line += "BEST_RANK=32\n"
else:
    s = best_name[1:]
    line += f"BEST_EARLY=1\nBEST_ALPHA=0\nBEST_SCALE=0.{s}\n"
    line += "BEST_RANK=16\n"
line += f"BEST_P32={best_p:.4f}\nBASE_P32={base:.4f}\n"
line += f"BEST_DELTA={delta:.4f}\n"
line += f"BEST_OK={1 if delta >= 0.15 else 0}\n"
with open(os.path.join(D, "BEST.sh"), "w", encoding="utf-8") as f:
    f.write(line)
print("[pick] wrote BEST.sh")
