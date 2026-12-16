# -*- coding: utf-8 -*-
"""E21 预检: 训练集 gold 轨迹上四邻锚点值的分布(只看 T1 可达样本, --view nl_grid2d)。

回答"深带数值外推"风险: 深带 gold 轨迹上锚点绝对值大量落在 40–49,
训练集若在这个区间几乎没有监督, E21 失败就分不清"显式值记忆不行"还是"数字没学过"。
用法: python _e21_anchor_dist.py data/mix_M50_d4_g2d
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env
from harpll.train_e21_anchor import anchor_values


def collect(data_dir, anchor_mode="abs"):
    path = os.path.join(data_dir, "samples.jsonl")
    cnt = Counter()
    len_cnt = Counter()
    n_rec = n_steps = 0
    opt_hist = Counter()
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("split_role") != "train" or r.get("family") != "T1":
            continue
        if r["answer"].get("unreachable") or "nl_grid2d" not in (r.get("views") or {}):
            continue
        n_rec += 1
        acts = r["answer"]["actions"]
        len_cnt[len(acts)] += 1
        env = T1Env(r["params"])
        s = env.init_state()
        for a in acts:
            for v in anchor_values(env, s, mode=anchor_mode).values():
                if isinstance(v, int):
                    cnt[v] += 1
            n_steps += 1
            opt_hist[env.bfs(s)] += 1
            s = env.step(s, a)
    return cnt, len_cnt, opt_hist, n_rec, n_steps


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/mix_M50_d4_g2d"
    cnt, len_cnt, opt_hist, n_rec, n_steps = collect(data_dir)
    tot = sum(cnt.values())
    print(f"[e21dist] {data_dir} T1 训练记录={n_rec} gold 步={n_steps} 数值锚点格={tot}")
    print("[e21dist] 最优长度分布:", " ".join(f"{k}:{len_cnt[k]}" for k in sorted(len_cnt)))
    print("[e21dist] 锚点值桶:")
    for lo in range(0, 60, 5):
        c = sum(v for k, v in cnt.items() if lo <= k < lo + 5)
        print(f"[e21dist]   [{lo:2d},{lo + 5:2d}) {c:7d} {100 * c / max(tot, 1):5.2f}%")
    print("[e21dist] 锚点最大值:", max(cnt) if cnt else None)
    hi = sum(v for k, v in cnt.items() if k >= 40)
    print(f"[e21dist] >=40 的锚点格: {hi} ({100 * hi / max(tot, 1):.2f}%)")
    # 每题"当前剩余距离"(= 需写出的最大锚点 + 1 的量级)的首步值分布
    print("[e21dist] 首步剩余距离 D(start) 分布:",
          " ".join(f"{k}:{opt_hist[k]}" for k in sorted(opt_hist)))
    ge40 = sum(v for k, v in len_cnt.items() if k >= 40)
    print(f"[e21dist] 最优长度 >=40 的训练记录: {ge40}/{n_rec} ({100 * ge40 / max(n_rec, 1):.2f}%)")


if __name__ == "__main__":
    main()
