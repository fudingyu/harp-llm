# -*- coding: utf-8 -*-
"""核实第二意见 §13.2 的指控:

  "『有振荡题 0/43』是判分规则的必然结果,不是关于模型的发现。
   成功要求轨迹长度恰好等于最短长度 ⇒ 任何含回访的轨迹必然更长 ⇒ 必然失败。"

若成立,我在 §47.5b 把恒真式当成了经验规律,必须改。
若部分成立,要精确说明哪部分是恒真、哪部分仍有信息量。

做法:对每条轨迹
  1. 算回访步数与 2-步振荡数;
  2. 算轨迹长度 vs 最优长度;
  3. 检查"有回访 ⇒ 长度 > 最优"是否零例外;
  4. 检查"有回访 ⇒ 失败"是否零例外;
  5. 关键:**反过来**——"失败 ⇒ 有回访"是否成立?
     若不成立,说明"有回访 ⇒ 失败"虽然是恒真,但失败还有很多别的原因,
     那么"振荡"确实是失败的**充分非必要**条件,恒真式这一点他说对了。
  6. 再算:不含回访的失败题有多少?(这些是"振荡解释不了"的失败)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harpll.t1_value import T1Env
from harpll.t1_path import verify

for tag, ddir, split in [("m50_in", "data/pilot_v8", "ood_len"),
                         ("m50_deep", "data/ood_len3", "ood_len3")]:
    tp = f"out_calib/s12_{tag}_traj.json"
    if not os.path.isfile(tp):
        print(f"[{tag}] MISSING {tp}")
        continue
    traj = json.load(open(tp))
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = {r["sample_id"]: r for r in recs
            if r["split_role"] == split and r["family"] == "T1"}

    print(f"\n{'='*70}\n[{tag}]")
    for arm in ("free", "free_nv"):
        rows = []
        for sid, arms in traj.items():
            if arm not in arms:
                continue
            rec = pool[sid]
            pairs = arms[arm]                       # [[state, action], ...]
            states = [tuple(s) for s, a in pairs]
            acts = [a for s, a in pairs]
            # 轨迹可能因 zip 截断少了末状态,补一个(用 env.step 推)
            env = T1Env(rec["params"])
            s = env.init_state()
            full = [s]
            for a in acts:
                s = env.step(s, a)
                full.append(s)
            n_steps = len(acts)
            opt = rec["answer"]["optimal_len"]
            seen = {full[0]}
            rev = 0
            for st in full[1:]:
                if st in seen:
                    rev += 1
                seen.add(st)
            osc = sum(1 for t in range(2, len(full)) if full[t] == full[t - 2])
            v = verify(rec["params"], acts)
            ok = bool(v["ok"] and v.get("optimal"))
            rows.append({"sid": sid, "ok": ok, "steps": n_steps, "opt": opt,
                         "rev": rev, "osc": osc, "reached": bool(v["ok"])})

        n = len(rows)
        ok = sum(r["ok"] for r in rows)
        print(f"\n  [{arm}] n={n} ok={ok}")
        # 恒真检验
        rev_gt_opt = sum(1 for r in rows if r["rev"] > 0 and r["steps"] > r["opt"])
        rev_n = sum(1 for r in rows if r["rev"] > 0)
        rev_fail = sum(1 for r in rows if r["rev"] > 0 and not r["ok"])
        ok_with_rev = sum(1 for r in rows if r["rev"] > 0 and r["ok"])
        ok_with_osc = sum(1 for r in rows if r["osc"] > 0 and r["ok"])
        osc_n = sum(1 for r in rows if r["osc"] > 0)
        # 反向:失败中不含回访的有多少
        fail = [r for r in rows if not r["ok"]]
        fail_norev = [r for r in fail if r["rev"] == 0]
        fail_noosc = [r for r in fail if r["osc"] == 0]
        print(f"    有回访的题 {rev_n};其中 长度>最优 {rev_gt_opt}(恒真检验),"
              f"失败 {rev_fail},成功 {ok_with_rev}")
        print(f"    有振荡的题 {osc_n};其中成功 {ok_with_osc}")
        print(f"    失败 {len(fail)} 题中:无回访 {len(fail_norev)},无振荡 {len(fail_noosc)}")
        # 无回访失败题:它们为什么失败?
        if fail_norev:
            over = sum(1 for r in fail_norev if r["steps"] > r["opt"])
            under = sum(1 for r in fail_norev if r["steps"] < r["opt"])
            notreach = sum(1 for r in fail_norev if not r["reached"])
            print(f"      无回访失败分解:步数>最优 {over},<最优 {under},未到达 {notreach}")
