# -*- coding: utf-8 -*-
"""E17a:模型不训练,直接写出"当前位置某邻格到终点的距离",与 env.bfs 逐个比。

这是路线 B(每步先写四邻距离再选动作)的前提检验:
  若模型不训练就写不准,路线 B 的 3 小时训练是在赌"学会一个它现在完全不会的子任务";
  若写得相当准、只是选动作时不用,路线 B 的把握就大。

问法(每个方向单独一次前缀,互不串行):
    <题面 + 已走步骤> + "四邻距离: 上="      → 贪心解码一个整数(遇逗号停)
真值 = env.bfs(step(s, a));越界/障碍的真值记为 None,不计入准确率,单独看模型是否给了数字。

数字 0–9 是单 token(15–24),所以"整数"要自回归解码,最多 2 位。

对照臂 --ask-action:同一位置改问"第k步: "的动作分布,得到"选中的动作是否落在最短路上",
这样"算距离"与"选动作"在同一批状态上可以直接比。

用法(VPS):
  python _e17_neighbor_probe.py --root out_m50r/R --device cuda
输出: out_calib/e17_neighbor.json
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")

import torch

from harpll.t1_value import (ACTIONS, T1Env, _a_ids, load_model, load_tok,
                             state_text)

ZH = {"U": "上", "D": "下", "L": "左", "R": "右"}
BANDS = (("in", "data/pilot_v8", "ood_len"),
         ("mid", "data/ood_len2", "ood_len2"),
         ("deep", "data/ood_len3", "ood_len3"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out_m50r/R")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--per-problem", type=int, default=8, help="每题最多问几个状态")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out", default="out_calib/e17_neighbor.json")
    args = ap.parse_args()

    tok = load_tok()
    aid = _a_ids(tok)
    dg = [tok(str(i))["input_ids"][0] for i in range(10)]
    comma = tok(",")["input_ids"][0]
    m = load_model(args.root, args.seed, args.cond, args.device)
    m.eval()

    def next_logits(ids):
        h = m.model(input_ids=torch.tensor([ids], device=args.device)
                    ).last_hidden_state[0, -1]
        return m.lm_head(h).float()

    def write_number(ids):
        """自回归贪心解码一个整数:数字位继续,遇到非数字停。最多 3 位。"""
        got = []
        for _ in range(3):
            top = int(torch.argmax(next_logits(ids)).item())
            if top not in dg:
                break
            got.append(dg.index(top))
            ids = ids + [top]
        return (int("".join(map(str, got))) if got else None)

    def pick_action(ids, legal):
        lg = next_logits(ids)
        p = torch.softmax(lg[torch.tensor([aid[a] for a in legal])], -1)
        return legal[int(torch.argmax(p).item())]

    report = {}
    t0 = time.time()
    for name, ddir, split in BANDS:
        recs = [json.loads(l) for l in open(os.path.join(ddir, "samples.jsonl"),
                                          encoding="utf-8")]
        pool = [r for r in recs if r.get("split_role") == split
                and r.get("family") == "T1"][:args.limit]
        n_st = 0
        dist = {"n": 0, "exact": 0, "within1": 0, "num": 0, "abs_err": 0}
        dist_opt = {"n": 0, "exact": 0}          # 只看最优动作那一格
        act = {"n": 0, "on_path": 0}
        for r in pool:
            env = T1Env(r["params"])
            acts = r["answer"]["actions"]
            step = max(1, len(acts) // args.per_problem)
            s = env.init_state()
            path = []
            for j, a in enumerate(acts):
                if j % step == 0:
                    legal = env.legal(s)
                    dcur = env.bfs(s)
                    a_chosen = pick_action(tok(state_text(r, path) + f"第{len(path)+1}步: ")["input_ids"], legal)
                    act["n"] += 1
                    act["on_path"] += int(env.bfs(env.step(s, a_chosen)) == dcur - 1)
                    for x in legal:
                        t = env.bfs(env.step(s, x))
                        if t is None:
                            continue
                        pre = state_text(r, path) + f"四邻距离: {ZH[x]}="
                        p = write_number(tok(pre)["input_ids"])
                        dist["n"] += 1
                        if p is not None:
                            dist["num"] += 1
                            dist["abs_err"] += abs(p - t)
                            dist["exact"] += int(p == t)
                            dist["within1"] += int(abs(p - t) <= 1)
                        if t == dcur - 1:
                            dist_opt["n"] += 1
                            dist_opt["exact"] += int(p == t)
                    n_st += 1
                s = env.step(s, a)
                path.append((a, s))
        report[name] = {
            "states": n_st,
            "dist": {k: (round(v / max(dist["n"], 1), 4) if k in ("exact", "within1", "num")
                          else v) for k, v in dist.items() if k != "abs_err"}
                     | {"mae": round(dist["abs_err"] / max(dist["num"], 1), 3)},
            "dist_on_optimal": {"n": dist_opt["n"],
                                "exact": round(dist_opt["exact"] / max(dist_opt["n"], 1), 4)},
            "action": {"n": act["n"], "on_path": round(act["on_path"] / max(act["n"], 1), 4)},
        }
        b = report[name]
        print(f"[e17:{name}] 状态 {b['states']}  写距离: 精确 {b['dist']['exact']:.1%} "
              f"±1 {b['dist']['within1']:.1%} 出数率 {b['dist']['num']:.1%} MAE {b['dist']['mae']}  "
              f"最优格精确 {b['dist_on_optimal']['exact']:.1%}  |  选动作在最短路上 "
              f"{b['action']['on_path']:.1%}", flush=True)
    json.dump({"args": vars(args), "report": report, "sec": round(time.time() - t0)},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[e17] DONE -> {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
