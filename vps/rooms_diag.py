# -*- coding: utf-8 -*-
"""rooms 短板诊断(零 GPU 部分)。

T1 最优判定性质: 合法路径达到目标且总步数 = d(start) 当且仅当每一步
都使 bfs 距离恰好 -1。故"首次非最优步"= 首次选择的动作没有把 d 减 1。
对每次失败记录该步:
  - chosen 动作、d_prev、d_new;
  - 当时是否存在能把 d 减 1 的合法动作(存在=模型排名问题; 不存在=已进死胡同);
  - chosen 是否直接进入"目标不可达"状态(bfs=None)。
输入: 三个 seed 的 filter_actions.json。
"""
import json
import sys

from harpll.t1_value import T1Env
from harpll.t1_path import verify

DATA = "data/pilot_v5/samples.jsonl"
recs = {}
for line in open(DATA, encoding="utf-8"):
    r = json.loads(line)
    recs[r["sample_id"]] = r

DUMPS = [("s13", "out_t1_value/filter_actions.json"),
         ("s14", "out_t1_value_s14/filter_actions.json"),
         ("s15", "out_t1_value_s15/filter_actions.json")]


def feasible(env, s):
    """(d, 是否存在合法动作使 d 减 1, chosen 后是否不可达) 由调用方组合。"""
    return env.bfs(s)


def diag_one(rec, acts):
    env = T1Env(rec["params"])
    s = env.init_state()
    d0 = env.bfs(s)
    path = []
    first_bad = None
    for i, a in enumerate(acts):
        legal = env.legal(s)
        d_prev = env.bfs(s)
        cands = {x: env.bfs(env.step(s, x)) for x in legal}
        good = [x for x, d in cands.items() if d is not None and d_prev is not None
                and d == d_prev - 1]
        s = env.step(s, a)
        path.append(a)
        d_new = env.bfs(s)
        if first_bad is None and (d_prev is None or d_new is None
                                  or d_new != d_prev - 1):
            first_bad = {
                "step": i + 1, "chosen": a, "d_prev": d_prev, "d_new": d_new,
                "n_legal": len(legal), "n_good": len(good),
                "good_exists": bool(good),
                "good_actions": good[:4],
                "chosen_unreachable": d_new is None,
                "pos": (s[0], s[1]),
            }
    v = verify(rec["params"], acts)
    ok = bool(v["ok"] and v.get("optimal"))
    return d0, path, first_bad, ok


for tag, path in DUMPS:
    try:
        d = json.load(open(path, encoding="utf-8"))
    except FileNotFoundError:
        print(f"[{tag}] 缺 {path}", flush=True)
        continue
    ids = [k for k in d if not k.startswith("__")
           and recs[k]["family"] == "T1"
           and recs[k]["split_role"] == "ood_len"]
    per_t = {}
    rows = []
    for sid in ids:
        rec = recs[sid]
        t = rec["template_id"]
        env = T1Env(rec["params"])
        acts = d[sid]
        d0, p, fb, okv = diag_one(rec, acts)
        st = per_t.setdefault(t, [0, 0])
        st[1] += 1
        st[0] += int(okv)
        if not okv:
            rows.append((sid, d0, fb, len(acts)))
    print(f"[{tag}] ood_len 逐模板 " +
          " ".join(f"{k.split('-')[-1]}={v[0]}/{v[1]}" for k, v in sorted(per_t.items())), flush=True)
    rooms = [r for r in rows if recs[r[0]]["template_id"].endswith("rooms-01")]
    print(f"[{tag}] rooms 失败 {len(rooms)} 条:", flush=True)
    for sid, d0, fb, L in rooms:
        if fb is None:
            print(f"   {sid} d0={d0} len={L} 无分歧但未判优", flush=True)
            continue
        print(f"   {sid} d0={d0} len={L} 首错step={fb['step']} chosen={fb['chosen']} "
              f"d {fb['d_prev']}->{fb['d_new']} good_exists={fb['good_exists']} "
              f"good={fb['good_actions']} unreach={fb['chosen_unreachable']}", flush=True)
    # 汇总分类
    cls = {"no_good_available": 0, "good_available": 0, "chosen_unreachable": 0,
           "no_divergence": 0}
    for sid, d0, fb, L in rooms:
        if fb is None:
            cls["no_divergence"] += 1
        elif fb["chosen_unreachable"]:
            cls["chosen_unreachable"] += 1
        elif fb["good_exists"]:
            cls["good_available"] += 1
        else:
            cls["no_good_available"] += 1
    print(f"[{tag}] rooms 首错分类 {cls}", flush=True)
