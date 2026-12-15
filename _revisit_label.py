# -*- coding: utf-8 -*-
"""可行性:能否把"回访步"干净地分成"绕行需要"与"振荡"?

训练侧方案的前提是:两类回访步可区分,且标签可自动生成(不需人工)。

判据(gold 路径上,零模型可算):
  对每个"gold 要走到已访问状态"的步:
    - 该步之后 BFS 距离是否**减小**? 减小 ⇒ 这是"绕行"(有意义的回头)
    - 若 BFS 距离**不变或增大** ⇒ 这是"无意义回访"
另外对"偏离后的状态"(模拟模型走错)也做同样分类。

产出:两类各有多少步,能否作为训练信号的标签。
"""
import json, sys
from collections import deque
sys.path.insert(0, ".")
from harpll.t1_value import T1Env


def bfs_dist(env, s0):
    if env.is_goal(s0):
        return 0
    seen = {s0: 0}
    q = deque([s0])
    while q:
        cur = q.popleft()
        d = seen[cur]
        for a in env.legal(cur):
            nxt = env.step(cur, a)
            if nxt in seen:
                continue
            if env.is_goal(nxt):
                return d + 1
            seen[nxt] = d + 1
            q.append(nxt)
    return None


for tag, ddir, split in [("in", "data/pilot_v8", "ood_len"),
                         ("deep", "data/ood_len3", "ood_len3")]:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    revisits = 0
    productive = 0      # 回访后 BFS 距离减小
    unproductive = 0    # 回访后 BFS 距离不变或增大
    tot = 0
    per_tmpl = {}
    for r in pool:
        env = T1Env(r["params"])
        s = env.init_state()
        seen = {s}
        for a in r["answer"]["actions"]:
            tot += 1
            d_before = bfs_dist(env, s)
            nxt = env.step(s, a)
            if nxt in seen:
                revisits += 1
                d_after = bfs_dist(env, nxt)
                t = r["template_id"].split("-")[-2]
                per_tmpl.setdefault(t, [0, 0])
                if d_after is not None and d_before is not None and d_after < d_before:
                    productive += 1
                    per_tmpl[t][0] += 1
                else:
                    unproductive += 1
                    per_tmpl[t][1] += 1
            s = nxt
            seen.add(s)
    print(f"== {tag}  gold 步 {tot}")
    print(f"   回访步(gold 走到已访问状态): {revisits} = {revisits/tot*100:.2f}%")
    print(f"     其中 BFS 距离减小(有意义绕行): {productive} "
          f"= {productive/max(revisits,1)*100:.0f}%")
    print(f"     其中 BFS 不变/增大(无意义): {unproductive} "
          f"= {unproductive/max(revisits,1)*100:.0f}%")
    print(f"   按模板(有意义/无意义): {per_tmpl}")
    print()
