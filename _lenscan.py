# -*- coding: utf-8 -*-
"""扫各数据集 split 的长度与模板分布,确定深带到底是哪个文件。"""
import json, os, statistics, collections

for d in ["pilot_v8", "ood_len2", "ood_len3", "mix_M50", "long_train"]:
    p = os.path.join("data", d, "samples.jsonl")
    if not os.path.exists(p):
        print("==", d, "MISSING")
        continue
    recs = [json.loads(l) for l in open(p, encoding="utf-8")]
    sp = collections.Counter(r["split_role"] for r in recs)
    print("==", d, "total", len(recs), dict(sp))
    for role in sorted(sp):
        pool = [r for r in recs
                if r["split_role"] == role and r["family"] == "T1"]
        if not pool:
            continue
        Ls = [r["answer"]["optimal_len"] for r in pool]
        t = collections.Counter(r["template_id"] for r in pool)
        print("   %-14s n=%-5d topt %2d/%4.1f/%2d  %s"
              % (role, len(pool), min(Ls), statistics.median(Ls), max(Ls),
                 dict(t)))
