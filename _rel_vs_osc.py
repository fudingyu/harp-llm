# -*- coding: utf-8 -*-
"""决定性问题:rel 格式(知道 BFS 距离 d)能否解决"2-步振荡"?

本轮已确立(§41-42):
  - 深带失败主因 = 同距候选间无判别信号 ⇒ 2-步振荡
  - rooms 振荡率 44.2%,gate 4.3%
  - 曼哈顿门控后深带仍有 59.7% 的步 ≥2 候选

rel 格式给的是 **BFS 距离 d**(oracle)。关键问题:
  在"曼哈顿门控后仍 ≥2 候选"的那些步上,用 BFS 距离能否把它们分开?
  若不能 ⇒ rel 与曼哈顿同盲,不值得做。
  若能 ⇒ rel 正好对症,值得在 M50 上重测。

对照三把尺子(gold 步上):
  manhattan   只看 |Δr|+|Δc| 最小   (现行门控)
  bfs_oracle  看 BFS 距离 d 最小     (rel 格式提供的信息)
  both        先曼哈顿再 BFS         (rel + 门控叠加)

报:门控后仍 ≥2 候选的步数、BFS 能进一步唯一化的步数。
"""
import json, os, sys, collections
from collections import deque
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env

BANDS = [("in", "data/pilot_v8", "ood_len"),
         ("deep", "data/ood_len3", "ood_len3")]


def man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def bfs_dist(env, s0, cap=4000):
    """从 s0 到 goal 的 BFS 最短距离(按 T1Env 合法动作)。
    无解返回 None。gate 题需处理开关状态(env.step 已含 hs 位)。"""
    if env.is_goal(s0):
        return 0
    seen = {s0: 0}
    q = deque([s0])
    while q:
        cur = q.popleft()
        d = seen[cur]
        if d > cap:
            return None
        for a in env.legal(cur):
            nxt = env.step(cur, a)
            if nxt in seen:
                continue
            if env.is_goal(nxt):
                return d + 1
            seen[nxt] = d + 1
            q.append(nxt)
    return None


for tag, ddir, split in BANDS:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]

    n_steps = 0
    gate_multi = 0        # 曼哈顿门控后仍 ≥2
    bfs_fix = 0           # 其中 BFS 距离能唯一化
    bfs_same = 0          # 其中 BFS 距离也全并列
    bfs_worse = 0         # BFS 反而选不出 gold(并列但含 gold)
    gold_in_gate = 0      # gold 在门控候选里
    by_tmpl = collections.defaultdict(lambda: [0, 0, 0])  # steps, gate_multi, bfs_fix

    for r in pool:
        env = T1Env(r["params"])
        s = env.init_state()
        tm = r["template_id"].split("-")[-2]
        for a in r["answer"]["actions"]:
            legal = env.legal(s)
            n_steps += 1
            by_tmpl[tm][0] += 1
            cand = legal
            if not env.gate:
                cur = man(env, s)
                m1 = {x: man(env, env.step(s, x)) for x in legal}
                best = min(m1.values())
                if best < cur:
                    cand = [x for x in legal if m1[x] == best]
            if a in cand:
                gold_in_gate += 1
            if len(cand) > 1:
                gate_multi += 1
                by_tmpl[tm][1] += 1
                # 用 BFS 距离破并列
                ds = {x: bfs_dist(env, env.step(s, x)) for x in cand}
                ds = {k: v for k, v in ds.items() if v is not None}
                if not ds:
                    bfs_same += 1
                    continue
                bd = min(ds.values())
                tied = [x for x in cand if ds.get(x) == bd]
                if len(tied) < len(cand):
                    bfs_fix += 1
                    by_tmpl[tm][2] += 1
                else:
                    bfs_same += 1
            s = env.step(s, a)

    print(f"== {tag}  gold 步 {n_steps}")
    print(f"   gold 落在曼哈顿门控候选内: {gold_in_gate}/{n_steps} = "
          f"{gold_in_gate/n_steps*100:.1f}%")
    print(f"   门控后仍 ≥2 候选: {gate_multi} ({gate_multi/n_steps*100:.1f}%)")
    print(f"   **其中 BFS 距离能唯一化: {bfs_fix} = "
          f"{bfs_fix/max(gate_multi,1)*100:.1f}% of 多候选步, "
          f"{bfs_fix/n_steps*100:.1f}% of 全部步**")
    print(f"   其中 BFS 也全并列: {bfs_same} "
          f"({bfs_same/max(gate_multi,1)*100:.1f}%)")
    print(f"   按模板:")
    for k, (st, gm, fx) in sorted(by_tmpl.items()):
        print(f"      {k:10s} 步={st:5d}  多候选={gm:5d}({gm/st*100:4.1f}%)  "
              f"BFS可解={fx:4d}({fx/max(gm,1)*100:4.1f}%)")
    print()
