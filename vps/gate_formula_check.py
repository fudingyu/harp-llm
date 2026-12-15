# -*- coding: utf-8 -*-
"""门公式修复影响审计(零 GPU)。
旧: via 末项用 abs(gc[1]-gr) 误写成目标行; 新: abs(gc[1]-gc)。
对 gate 记录比较新旧 min_answer_steps, 并沿已落盘的 filter 动作重放
(过滤动作只依赖前缀, 与停止判据无关, 故重放=新判据下的精确结果)。
"""
import json
from harpll.t1_value import T1Env
from harpll.t1_path import verify, bfs_dist

DATA = "data/pilot_v5/samples.jsonl"
recs = {}
for line in open(DATA, encoding="utf-8"):
    r = json.loads(line)
    recs[r["sample_id"]] = r


def bounds(env):
    sr, sc = env.start
    gr, gc = env.goal
    direct = abs(sr - gr) + abs(sc - gc)
    if not env.gate:
        return direct, direct
    a = (abs(sr - env.sw[0]) + abs(sc - env.sw[1])
         + abs(env.sw[0] - env.gc[0]) + abs(env.sw[1] - env.gc[1]))
    old = a + abs(env.gc[0] - gr) + abs(env.gc[1] - gr)
    new = a + abs(env.gc[0] - gr) + abs(env.gc[1] - gc)
    return min(direct, old), min(direct, new)


def replay(env, acts, bound):
    s = env.init_state()
    pref = []
    for a in acts:
        pref.append(a)
        s = env.step(s, a)
        if env.is_goal(s) and len(pref) >= bound:
            return pref
    return pref


def score(rec, pref):
    v = verify(rec["params"], pref)
    return bool(v["ok"] and v.get("optimal")), v.get("reason")


all_gate = [r for r in recs.values()
            if r["family"] == "T1" and r["params"].get("gate")]
diff = [(r["sample_id"], bounds(T1Env(r["params"])), bfs_dist(r["params"]))
        for r in all_gate]
diff = [d for d in diff if d[1][0] != d[1][1]]
print(f"[bounds] gate 记录 {len(all_gate)} 条, 新旧界不同 {len(diff)} 条", flush=True)
for sid, (bo, bn), opt in diff[:20]:
    print(f"  {sid} old={bo} new={bn} bfs_opt={opt}", flush=True)
over = [d for d in diff if d[1][0] > d[2]]
print(f"[bounds] 旧界严格大于真实最短路 {len(over)} 条", flush=True)

for tag, path in [("s13", "out_t1_value/filter_actions.json"),
                  ("s14", "out_t1_value_s14/filter_actions.json"),
                  ("s15", "out_t1_value_s15/filter_actions.json")]:
    try:
        d = json.load(open(path, encoding="utf-8"))
    except FileNotFoundError:
        print(f"[{tag}] 缺 {path}, 跳过", flush=True)
        continue
    for sp in ["iid_val", "iid_test", "ood_comp", "ood_len"]:
        ids = [k for k in d if not k.startswith("__")
               and recs[k]["split_role"] == sp
               and recs[k]["family"] == "T1"
               and recs[k]["params"].get("gate")]
        if not ids:
            continue
        old_ok = new_ok = 0
        changed = []
        for sid in ids:
            env = T1Env(recs[sid]["params"])
            bo, bn = bounds(env)
            po = replay(env, d[sid], bo)
            pn = replay(env, d[sid], bn)
            oo, ro = score(recs[sid], po)
            on, rn = score(recs[sid], pn)
            old_ok += oo
            new_ok += on
            if oo != on or bo != bn:
                changed.append((sid, bo, bn, len(po), len(pn), oo, on, ro, rn))
        print(f"[{tag}] {sp} gate n={len(ids)} 旧判据 ok={old_ok} "
              f"新判据 ok={new_ok} 变化 {len(changed)}", flush=True)
        for c in changed[:15]:
            print("   ", c, flush=True)
