# -*- coding: utf-8 -*-
"""同一预算下的符号侧对照:振荡率是不是"200 步预算"的产物?

背景(2026-12-09):
  §41.3 的"94-98% 轨迹陷入 2-步振荡"来自 `_cycle_diag.py`,它用 max_steps=200,
  且判据是"轨迹**最后 8 个状态**有周期"。
  模型 free 臂用的是 max_steps=topt*1.6(深带约 69),判据是"全轨迹曾出现 A→B→A"。

  两个口径都不同,所以 47/50 不能外推到模型。

本脚本把符号策略放到**与模型完全相同的口径**下重测:
  - max_steps = max(40, topt*1.6)   ← 与 _s12_discriminator 一致
  - 振荡判据 = 全轨迹曾出现 A→B→A    ← 与 _s12_discriminator 一致

若此口径下符号侧振荡率仍很高 ⇒ 振荡是策略属性,预算不是主因;
若大幅下降            ⇒ 47/50 是 200 步预算的产物,我的原始表述需要改。

同时给出 manhattan / manh_novisit 两臂的成功率,可直接与
zero_model.json(那是 topt*1.6 口径吗?需核对)对照。
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env
from harpll.t1_path import verify

BANDS = [("in", "data/pilot_v8", "ood_len"),
         ("deep", "data/ood_len3", "ood_len3")]


def man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def trace(env, ban, max_steps):
    s = env.init_state()
    seen, path, states = {s}, [], [s]
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        pool = legal
        if ban:
            nv = [a for a in legal if env.step(s, a) not in seen]
            if nv:
                pool = nv
        a = min(pool, key=lambda x: man(env, env.step(s, x)))
        s = env.step(s, a)
        seen.add(s)
        path.append(a)
        states.append(s)
    return path, states


def osc_ever(states):
    """全轨迹曾出现的 2-步振荡步数(A→B→A)。与 _s12_discriminator 同口径。"""
    return sum(1 for t in range(2, len(states)) if states[t] == states[t - 2])


def revisit(states):
    seen = {states[0]}
    rev = 0
    for st in states[1:]:
        if st in seen:
            rev += 1
        seen.add(st)
    return rev


out = {}
for tag, ddir, split in BANDS:
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    print(f"\n[{tag}] n={len(pool)}", flush=True)
    row = {}
    for arm, ban in (("manhattan", False), ("manh_novisit", True)):
        ok = 0
        n_osc = 0
        tot_rev = tot_steps = 0
        per = []
        for r in pool:
            ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
            path, states = trace(T1Env(r["params"]), ban, ms)
            v = verify(r["params"], path)
            o = bool(v["ok"] and v.get("optimal"))
            ok += o
            ne = osc_ever(states)
            rv = revisit(states)
            nst = len(states) - 1
            n_osc += bool(ne)
            tot_rev += rv
            tot_steps += nst
            per.append([r["sample_id"], r["template_id"], int(o), nst, rv, ne])
        row[arm] = {"ok": ok, "n": len(pool), "n_osc": n_osc,
                    "rev": tot_rev, "steps": tot_steps, "per": per}
        print(f"[{tag}] {arm:14s} {ok}/{len(pool)} = {ok/len(pool):.3f}  "
              f"含2步振荡 {n_osc}/{len(pool)} = {n_osc/len(pool):.3f}  "
              f"回访步 {tot_rev}/{tot_steps} = {tot_rev/max(tot_steps,1):.3f}",
              flush=True)
    out[tag] = row

json.dump(out, open("out_calib/sym_samebudget.json", "w"),
          ensure_ascii=False, indent=1)
print("\n[sym] DONE -> out_calib/sym_samebudget.json", flush=True)
