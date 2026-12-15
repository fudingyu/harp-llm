# -*- coding: utf-8 -*-
"""N5:按"已访问占比"阈值触发禁回访(连续调节,非二分)。

依据 §19 的 2x2 + 零模型指标:
  gold 步上"门控候选里已访问的比例":带内 corridor 2.6% / rooms 4.7%,
  深带 corridor 7.1% / rooms 10.3% ⇒ 深带是带内的 2-3 倍,且不需模板名。

规则:当前步的门控候选里,若"走到已访问状态"的比例 ≥ tau,则只保留未访问的;
      否则保持原样(允许回头)。
  tau=1.0 ⇒ 永不禁(等价 A 臂)
  tau=0.0 ⇒ 一律禁(等价 C 臂)
  中间值 ⇒ 连续调节

四档 tau 扫描(0.0 / 0.34 / 0.5 / 0.67),两带各 50 题。
判据:
  带内:存在 tau 使 ≥ 0.70(不掉,对照 A 的 0.740)
  深带:存在 tau 使 rooms ≥ 3/17 且总 ≥ 0.36
"""
import json, os, sys, time
sys.path.insert(0, "/root/harpll_cot_env")
import torch
from harpll.t1_value import (load_model, load_tok, _a_ids, model_action_probs,
                             eval_actions, T1Env, _rollout_score, _rollout_score_nv)
import os as _o
SCORER = _rollout_score_nv if _o.environ.get("N5_SCORER","nv")=="nv" else _rollout_score

tok = load_tok(); aid = _a_ids(tok)
m = load_model("out_m50r/R", 20261113, "F0", "cuda"); m.eval()
print("[n5] loaded", flush=True)

BANDS = [("in", "data/pilot_v8", "ood_len"),
         ("deep", "data/ood_len3", "ood_len3")]


def man(env, st):
    return abs(st[0] - env.goal[0]) + abs(st[1] - env.goal[1])


def run_arm(rec, max_steps, tau):
    env = T1Env(rec["params"])
    s = env.init_state()
    path, seen = [], {s}
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if not env.gate:
            cur = man(env, s)
            m1 = {a: man(env, env.step(s, a)) for a in legal}
            best = min(m1.values())
            if best < cur:
                cand = [a for a in legal if m1[a] == best]
            # 已访问占比触发禁回访
            if len(cand) > 1:
                n_vis = sum(1 for x in cand if env.step(s, x) in seen)
                if n_vis / len(cand) >= tau:
                    nv = [a for a in cand if env.step(s, a) not in seen]
                    if nv:
                        cand = nv
            if len(cand) > 1:
                sc = {x: SCORER(env, env.step(s, x)) for x in cand}
                b = max(sc.values())
                tied = [x for x in cand if sc[x] == b]
                if len(tied) < len(cand):
                    cand = tied
        if len(cand) == 1:
            a = cand[0]
        else:
            p = model_action_probs(m, tok, rec, path, "cuda", aid)
            a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        seen.add(s)
        path.append((a, s))
    return [a for a, _ in path]


TAUS = [float(x) for x in os.environ.get("N5_TAUS", "0.0,0.34,0.5,0.67").split(",")]
sel_band = os.environ.get("N5_BAND", "")
out = {}
for bname, ddir, split in BANDS:
    if sel_band and bname != sel_band:
        continue
    recs = [json.loads(l) for l in open(ddir + "/samples.jsonl", encoding="utf-8")]
    pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
    print(f"[n5] == {bname} n={len(pool)}", flush=True)
    out[bname] = {}
    for tau in TAUS:
        ok = 0; per = []; t0 = time.time()
        for i, r in enumerate(pool):
            ms = max(40, int(r["answer"]["optimal_len"] * 1.6))
            acts = run_arm(r, ms, tau)
            o, _ = eval_actions(r, acts)
            ok += int(o)
            per.append([r["sample_id"], r["template_id"], int(o)])
            if (i + 1) % 25 == 0:
                print(f"[n5] {bname} tau={tau} {i+1}/{len(pool)} ok={ok} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        tm = {}
        for sid, tid, o in per:
            k = tid.split("-")[-2]; tm.setdefault(k, [0, 0]); tm[k][0] += o; tm[k][1] += 1
        out[bname][str(tau)] = {"ok": ok, "n": len(pool), "per": per}
        print(f"[n5] {bname} tau={tau:4.2f} {ok}/{len(pool)} = {ok/len(pool):.3f}  "
              + json.dumps({k: f"{v[0]}/{v[1]}" for k, v in sorted(tm.items())},
                           ensure_ascii=False), flush=True)

json.dump(out, open(f"out_m50r/n5_{sel_band or 'all'}.json", "w"),
          ensure_ascii=False, indent=1)
print("[n5] DONE", flush=True)
