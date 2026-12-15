# -*- coding: utf-8 -*-
"""首错步行为模式(零 GPU): rooms/corridor/gate 的失败是"掉头回退"还是别的。"""
import json
import collections
from harpll.t1_value import T1Env
from harpll.t1_path import verify

DATA = "data/pilot_v5/samples.jsonl"
recs = {}
for line in open(DATA, encoding="utf-8"):
    r = json.loads(line)
    recs[r["sample_id"]] = r

OPP = {"U": "D", "D": "U", "L": "R", "R": "L"}

for tag, path in [("s13", "out_t1_value/filter_actions.json"),
                  ("s14", "out_t1_value_s14/filter_actions.json"),
                  ("s15", "out_t1_value_s15/filter_actions.json")]:
    try:
        d = json.load(open(path, encoding="utf-8"))
    except FileNotFoundError:
        print(f"[{tag}] 缺 {path}")
        continue
    ids = [k for k in d if not k.startswith("__") and recs[k]["family"] == "T1"
           and recs[k]["split_role"] == "ood_len"]
    agg = collections.defaultdict(lambda: collections.Counter())
    for sid in ids:
        rec = recs[sid]
        env = T1Env(rec["params"])
        s = env.init_state()
        acts = d[sid]
        v = verify(rec["params"], acts)
        if v["ok"] and v.get("optimal"):
            continue
        prev = None
        for i, a in enumerate(acts):
            dp = env.bfs(s)
            legal = env.legal(s)
            good = [x for x in legal
                    if env.bfs(env.step(s, x)) is not None and dp is not None
                    and env.bfs(env.step(s, x)) == dp - 1]
            s2 = env.step(s, a)
            dn = env.bfs(s2)
            if dp is None or dn is None or dn != dp - 1:
                key = rec["template_id"].split("-")[-2]
                c = agg[key]
                c["fail"] += 1
                if prev and prev == OPP[a]:
                    c["backtrack"] += 1
                if dn is not None and dp is not None and dn == dp + 1:
                    c["d+1"] += 1
                elif dn == dp:
                    c["d0"] += 1
                if good:
                    c["good_exists"] += 1
                c["step%02d" % min(i + 1, 20)] += 1
                break
            prev = a
            s = s2
    for k in sorted(agg):
        c = agg[k]
        n = c["fail"]
        print(f"[{tag}] {k}: fail={n} backtrack={c['backtrack']} "
              f"d+1={c['d+1']} d0={c['d0']} good_exists={c['good_exists']}", flush=True)
