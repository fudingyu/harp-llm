# -*- coding: utf-8 -*-
"""§12.1 判别器:模型自由生成里到底有没有"2-步振荡"?

第二意见 §12.1 的质疑(成立):我的"2-步振荡是主导机制"只在**符号策略**上测过
(_cycle_diag:曼哈顿贪心允许回访时 47/50 死循环),模型自由生成的振荡率从未测。

本脚本一趟做两件事:

  臂 FREE     : 合法掩码 = env.legal(s),模型概率 argmax。= 官方 free 基线
  臂 FREE_NV  : 合法掩码 = env.legal(s) 去掉"走到已访问状态"的动作(空则回退全合法)。
                不做曼哈顿门控、不做 rollout —— 就是 §12.1 说的最便宜判别器

同时统计 FREE 臂轨迹的:
  - 回访步数占比(revisit steps / total steps)
  - 含 2-步振荡(A→B→A)的题数
  - 有振荡题 vs 无振荡题的成功率

判据(§12.1):
  FREE_NV 与 FREE 无显著差异 ⇒ 振荡不是模型自由失败主因,"训练侧教禁回访"不必做
  FREE_NV 明显上升          ⇒ 机制对模型成立,值得投入

用法:
  python _s12_discriminator.py --band in     # pilot_v8/ood_len
  python _s12_discriminator.py --band deep   # ood_len3
  python _s12_discriminator.py --band mid    # ood_len2(本地缺,VPS 上有)
  python _s12_discriminator.py --band in --limit 5   # 冒烟
"""
import argparse, json, os, sys, time, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(int(os.environ.get("S12_THREADS", "6")))
from harpll.t1_value import (load_model, load_tok, _a_ids, model_action_probs,
                             eval_actions, T1Env)

BANDS = {
    "in":   ("data/pilot_v8", "ood_len"),
    "mid":  ("data/ood_len2", "ood_len2"),
    "deep": ("data/ood_len3", "ood_len3"),
}


def rollout(model, tok, rec, device, aid, max_steps, no_visit):
    """自由生成(可选禁回访掩码)。返回 (actions, states)。"""
    env = T1Env(rec["params"])
    s = env.init_state()
    path, states = [], [s]
    seen = {s}
    for _ in range(max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        cand = legal
        if no_visit:
            nv = [a for a in legal if env.step(s, a) not in seen]
            if nv:
                cand = nv
        p = model_action_probs(model, tok, rec, path, device, aid)
        a = max(cand, key=lambda x: p[x])
        s = env.step(s, a)
        path.append((a, s))
        states.append(s)
        seen.add(s)
    return [a for a, _ in path], states


def osc_stats(states):
    """回访步数、2-循环位置。states[0] 是初始状态。

    注意:seen 必须含起点。否则"第一步走出去、第二步回到起点"这种
    最典型的回访会被漏算(2026-12-09 修)。
    """
    n_steps = len(states) - 1
    seen = {states[0]}
    rev = 0
    for st in states[1:]:
        if st in seen:
            rev += 1
        seen.add(st)
    # 2-步振荡:A→B→A,即 states[t] == states[t-2]
    oscs = [t for t in range(2, len(states)) if states[t] == states[t - 2]]
    return n_steps, rev, len(oscs)


ap = argparse.ArgumentParser()
ap.add_argument("--band", required=True, choices=list(BANDS))
ap.add_argument("--root", default="out_s3/_m50root")
ap.add_argument("--seed", type=int, default=20261113)
ap.add_argument("--cond", default="F0")
ap.add_argument("--device", default="cpu")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max-steps", type=int, default=90,
                help="固定步数上限(对齐官方 _calib.py 的 90)。0=按 topt*1.6")
ap.add_argument("--tag", default="")
ap.add_argument("--data-dir", default="",
                help="覆盖数据目录(如 data/ood_len3_dt);split_role 不变")
args = ap.parse_args()

ddir, split = BANDS[args.band]
if args.data_dir:
    ddir = args.data_dir
p = ddir + "/samples.jsonl"
if not os.path.isfile(p):
    print(f"[s12] MISSING {p}  (中带本地缺,VPS 上有)", flush=True)
    sys.exit(2)

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, args.seed, args.cond, args.device); m.eval()
tag = args.tag or args.band
print(f"[s12:{tag}] loaded {args.root} on {args.device}", flush=True)

recs = [json.loads(l) for l in open(p, encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
if args.limit:
    pool = pool[:args.limit]
print(f"[s12:{tag}] n={len(pool)}", flush=True)

res = {"free": [], "free_nv": []}
osc_all = []
traj = {}
t0 = time.time()
for i, r in enumerate(pool):
    # 对齐官方 _calib.py 的 max_steps=90(固定值)。用 topt*1.6 会低估 free 的
    # 振荡机会:带内 topt 15-30 ⇒ 24-48 步,振荡走不到 90 步就被截断。
    ms = args.max_steps if args.max_steps else max(40, int(r["answer"]["optimal_len"] * 1.6))
    row = {"sample_id": r["sample_id"], "template_id": r["template_id"],
           "opt": r["answer"]["optimal_len"]}
    traj[r["sample_id"]] = {}
    for arm, nv in (("free", False), ("free_nv", True)):
        acts, states = rollout(m, tok, r, args.device, aid, ms, nv)
        ok, _ = eval_actions(r, acts)
        n_steps, rev, nosc = osc_stats(states)
        res[arm].append([r["sample_id"], r["template_id"], int(ok),
                         n_steps, rev, nosc])
        # 轨迹落盘:[[状态, 动作], ...],动作是"从该状态走到下一状态"的那一步
        traj[r["sample_id"]][arm] = [[list(st), a] for st, a in zip(states, acts)]
        if arm == "free":
            osc_all.append((r["sample_id"], r["template_id"], int(ok),
                            n_steps, rev, nosc))
    if (i + 1) % 5 == 0:
        of = sum(x[2] for x in res["free"])
        on = sum(x[2] for x in res["free_nv"])
        print(f"[s12:{tag}] {i+1}/{len(pool)} free={of} nv={on} "
              f"({time.time()-t0:.0f}s)", flush=True)


def summarize(rows):
    ok = sum(x[2] for x in rows)
    n = len(rows)
    tm = {}
    for sid, tid, o, ns, rv, no in rows:
        k = tid.split("-")[-2]
        tm.setdefault(k, [0, 0]); tm[k][0] += o; tm[k][1] += 1
    return ok, n, {k: f"{v[0]}/{v[1]}" for k, v in sorted(tm.items())}


print(f"\n[s12:{tag}] ===== 结果 =====", flush=True)
for arm in ("free", "free_nv"):
    ok, n, tm = summarize(res[arm])
    print(f"[s12:{tag}] {arm:8s} {ok}/{n} = {ok/n:.3f}  " +
          json.dumps(tm, ensure_ascii=False), flush=True)

# 振荡统计(用 FREE 臂,它才是"模型自由生成"的原貌)
n_osc = sum(1 for x in osc_all if x[5] > 0)
tot_rev = sum(x[4] for x in osc_all)
tot_steps = sum(x[3] for x in osc_all)
print(f"\n[s12:{tag}] FREE 臂振荡画像:", flush=True)
print(f"[s12:{tag}]   含2-步振荡题 {n_osc}/{len(osc_all)} = "
      f"{n_osc/max(len(osc_all),1):.3f}", flush=True)
print(f"[s12:{tag}]   回访步 {tot_rev}/{tot_steps} = "
      f"{tot_rev/max(tot_steps,1):.3f}", flush=True)
osc_rows = [x for x in osc_all if x[5] > 0]
non_rows = [x for x in osc_all if x[5] == 0]
if osc_rows:
    print(f"[s12:{tag}]   有振荡题成功率 {sum(x[2] for x in osc_rows)}/{len(osc_rows)} = "
          f"{sum(x[2] for x in osc_rows)/len(osc_rows):.3f}", flush=True)
if non_rows:
    print(f"[s12:{tag}]   无振荡题成功率 {sum(x[2] for x in non_rows)}/{len(non_rows)} = "
          f"{sum(x[2] for x in non_rows)/len(non_rows):.3f}", flush=True)

json.dump({"band": args.band, "root": args.root, "free": res["free"],
           "free_nv": res["free_nv"],
           "osc": {"n_osc": n_osc, "n": len(osc_all),
                   "rev": tot_rev, "steps": tot_steps}},
          open(f"out_calib/s12_{tag}.json", "w"), ensure_ascii=False, indent=1)
json.dump(traj, open(f"out_calib/s12_{tag}_traj.json", "w"),
          ensure_ascii=False)
print(f"[s12:{tag}] DONE -> out_calib/s12_{tag}.json", flush=True)
