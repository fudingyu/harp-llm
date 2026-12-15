# -*- coding: utf-8 -*-
"""符号侧:被迫放开回访时的替代规则(§46.7 提出的三个变体)。

已确立(2026-12-09):
  manh_novisit 的成功完全由"是否曾被迫放开回访"决定:
  被迫放开 32/50(带内)、34/50(深带) ⇒ 成功率 0/32、0/34。
  当前回退规则是"放开全部合法动作",等于放弃。

本脚本测三种替代规则,看能否把被迫放开的题救回来:

  ARM nv_full     : 当前规则。无候选 ⇒ 放开全部合法动作(= 基线)
  ARM nv_ring     : 无候选 ⇒ 只在"已访问格"里选距目标最近的(单步绕回)
  ARM nv_penalty  : 允许回访但已访问格加罚 d(等价于距离 + d),d=1/2/4
  ARM nv_once     : 允许回访 1 次,第 2 次强制未访问(用计数器)

判据:被迫放开的题里,成功率能否从 0% 抬起来;总成功率能否超过 0.08/0.14。
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env
from harpll.t1_path import verify

BANDS = [("in", "data/pilot_v8", "ood_len"),
         ("deep", "data/ood_len3", "ood_len3")]


def man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def run(env, arm, max_steps, penalty=2, max_rev=1):
    s = env.init_state()
    seen, path, states = {s}, [], [s]
    n_rev = 0
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        nxt = {a: env.step(s, a) for a in legal}
        nv = [a for a in legal if nxt[a] not in seen]
        visited = [a for a in legal if nxt[a] in seen]

        if arm == "nv_full":
            pool = nv if nv else legal
        elif arm == "nv_ring":
            # 无候选时,只在已访问格里选最近的(仍然禁回访,但被迫时必须动)
            pool = nv if nv else visited
        elif arm == "nv_penalty":
            # 允许回访,但已访问格的距离加罚。选择 = argmin(man + penalty*visited)
            def score(a):
                base = man(env, nxt[a])
                return base + (penalty if nxt[a] in seen else 0)
            pool = [min(legal, key=score)]
        elif arm == "nv_once":
            # 允许回访 max_rev 次;超过后强制未访问(无未访问则放开)
            if nv and n_rev >= max_rev:
                pool = nv
            elif nv:
                pool = legal          # 还没用完配额,允许回访
            else:
                pool = legal
        else:
            raise ValueError(arm)

        a = min(pool, key=lambda x: man(env, nxt[x]))
        if nxt[a] in seen:
            n_rev += 1
        s = nxt[a]
        seen.add(s)
        path.append(a)
        states.append(s)
    return path, states


def osc_ever(states):
    return sum(1 for t in range(2, len(states)) if states[t] == states[t - 2])


ARMS = ["nv_full", "nv_ring", "nv_penalty", "nv_once"]
PENALTIES = [1, 2, 4]

out = {}
for tag, ddir, split in BANDS:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    print(f"\n[{tag}] n={len(pool)}", flush=True)
    row = {}
    for arm in ARMS:
        for pen in ([None] if arm != "nv_penalty" else PENALTIES):
            name = arm if pen is None else f"{arm}_p{pen}"
            ok = n_osc = 0
            per = []
            for r in pool:
                ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
                p, st = run(T1Env(r["params"]), arm, ms,
                            penalty=pen or 2)
                v = verify(r["params"], p)
                o = bool(v["ok"] and v.get("optimal"))
                ok += o
                ne = osc_ever(st)
                n_osc += bool(ne)
                per.append([r["sample_id"], r["template_id"], int(o), ne])
            row[name] = {"ok": ok, "n": len(pool), "n_osc": n_osc, "per": per}
            print(f"[{tag}] {name:16s} {ok:2d}/{len(pool)} = {ok/len(pool):.3f}  "
                  f"振荡 {n_osc}/{len(pool)}", flush=True)
    out[tag] = row

json.dump(out, open("out_calib/sym_fallback.json", "w"),
          ensure_ascii=False, indent=1)
print("\n[symfb] DONE -> out_calib/sym_fallback.json", flush=True)
