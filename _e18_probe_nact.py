# -*- coding: utf-8 -*-
"""E18 训练日志里 nact=0 的排查:复算 ep1 order 第 8k 条记录的族/标注数。"""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "/root/harpll_cot_env")
from harpll.t1_value import load_tok
from harpll.train_e18_soft import build_rows_e18, episode_order_e18

tok = load_tok()
rows = build_rows_e18("data/mix_M50_d4_g2d", tok, "train", seed=1000,
                      view="nl_grid2d", ctx=2048)
print("[probe] rows", len(rows), "with ann", sum(1 for r in rows if r["ann"]))
rng = np.random.default_rng(20261113)
order = episode_order_e18(rows, rng)
for s in (20, 40, 60, 80, 100):
    r = order[8 * s - 1]
    print("[probe] step", s, "idx", 8 * s - 1,
          r["rec"].get("family"), r["rec"].get("template_id"),
          "nann", len(r["ann"]))
fam = [order[8 * s - 1]["rec"].get("family")
       for s in range(1, len(order) // 8 + 1)]
print("[probe] 第8槽的族分布:", Counter(fam))
m = {"T1": "1", "T2": "2", "T4": "4"}
print("[probe] 第8槽 1..120 序列:",
      "".join(m.get(x, "?") for x in fam[:120]))
print("[probe] 全序列前 60 族:",
      "".join(m.get(order[i]["rec"].get("family"), "?") for i in range(60)))
print("[probe] 全 order 中有标注的:", sum(1 for r in order if r["ann"]),
      "/", len(order))
print("[probe] 各族记录数:", Counter(r["rec"].get("family") for r in order))
