# -*- coding: utf-8 -*-
"""E22 读数: 4 个 realign JSON 的深带解题数 + McNemar 配对(N10=last对/pre错, N01=last错/pre对)。"""
import json
import os
import sys
from math import comb


def mcnemar_p(n10, n01):
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    p = sum(comb(n, i) for i in range(k + 1)) * 2 / (2 ** n)
    return min(1.0, p)


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    return d, {x[0]: int(x[2]) for x in d["free"]}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "out_calib"
    for w in ("e18cemargin", "e20lm"):
        pa = os.path.join(root, f"e12_{w}_realign_last_deep.json")
        pb = os.path.join(root, f"e12_{w}_realign_pre_deep.json")
        da, a = load(pa)
        db, b = load(pb)
        ids = sorted(a)
        n11 = sum(a[i] and b[i] for i in ids)
        n10 = sum(a[i] and not b[i] for i in ids)
        n01 = sum(not a[i] and b[i] for i in ids)
        n00 = sum(not a[i] and not b[i] for i in ids)
        print(
            f"[e22:{w}] last={sum(a.values())}/50 pre={sum(b.values())}/50 "
            f"paired(last,pre) 11={n11} 10={n10} 01={n01} 00={n00} "
            f"p={mcnemar_p(n10, n01):.4f} lm_hidden={da.get('lm_hidden')}/{db.get('lm_hidden')} "
            f"steps_ok={sum(x[1] for x in da['free'])}/{sum(x[1] for x in db['free'])}",
            flush=True,
        )


if __name__ == "__main__":
    main()
