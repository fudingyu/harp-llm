# -*- coding: utf-8 -*-
"""实验 8:区分"在 gold 路径上脱轨"与"已偏离后继续错"。

为什么需要(实验 5 留下的问题):
  实验 5 证明:给 gold 前缀后,绕行步续写 q=0.6657,优于非绕行 0.5999(p=0.020)。
  ⇒ 绕行步的局部结构**不难**。那为什么自生成时绕行步 hazard 是 25%?

  两个候选:
    (a) 探索覆盖:模型走不到绕行步所在的状态;
    (b) 局部判别:模型走到了,但在该步选错。

  `derail_probe` 的现有统计**无法区分**:它把"首次不保距"记为脱轨,
  但如果模型在第 5 步就已经偏离 gold 路径,第 20 步的"脱轨"其实是在
  一个**本来就不该到达的状态**上发生的,与 gold 路径上的绕行步无关。

本脚本的做法:
  对每题的贪心轨迹,逐步判定:
    1. 当前状态是否仍在 gold 最短路上(即 dist_from_start + bfs_to_goal == topt)
    2. 若在 gold 路径上且该步是 forced 步 → 这是"真·gold 路径上的 forced 步"
    3. 若已偏离 → 后续所有步都标记为 off-path

  然后分别统计:
    - on-path forced 步的正确率(真正的"局部判别"能力)
    - 首次偏离发生在第几步、该步是不是绕行步

关键判据:
  若 on-path forced 正确率 ≈ derail_probe 的 0.7152
    ⇒ 模型确实在 gold 路径上就选错 ⇒ (b) 局部判别问题 ⇒ 实验 4/7 对症
  若 on-path forced 正确率 显著高于 0.7152
    ⇒ 大量"脱轨"其实发生在已偏离的状态上 ⇒ (a) 探索覆盖 ⇒ 实验 4/7 需重新设计

用法(VPS):
  python -m harpll.offpath_probe --root out_k/best --data data/ood_len3 \
      --split ood_len3 --out out_d5/offpath.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .t1_value import (load_model, load_tok, _a_ids, T1Env, state_text,
                       ACTIONS)
from .train_t3_grpo import batch_logits, idx4_tensor
from .t1_path import canonical_path
from .geo import keep_actions


def _man(env, s):
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def on_gold(env, s, topt, step):
    """当前状态是否仍在 gold 最短路上?

    判据:从起点走了 step 步,若 step + bfs(s) == topt,则 s 在最短路上。
    (bfs(s) 是从 s 到目标的最短距离)
    """
    d = env.bfs(s)
    if d is None:
        return False
    return (step + d) == topt


def probe(model, tok, aid, pool, device):
    i4 = idx4_tensor(aid, device)
    rows, per = [], []
    for rec in pool:
        env = T1Env(rec["params"])
        s = env.init_state()
        topt = env.bfs(s)
        if topt is None:
            continue
        # gold 路径上的绕行步集合(按步序号)
        pr = rec["params"]
        acts, _ = canonical_path({"w": pr["w"], "h": pr["h"],
                                  "start": pr["start"], "goal": pr["goal"],
                                  "obstacles": sorted(pr["obstacles"]),
                                  "gate": pr["gate"]})
        gold_det = set()
        if acts:
            ss = env.init_state()
            for i, a in enumerate(acts, 1):
                keep = keep_actions(env, ss)
                if len(keep) == 1 and \
                        _man(env, env.step(ss, keep[0])) > _man(env, ss):
                    gold_det.add(i)
                ss = env.step(ss, a)

        path = []
        first_off = None
        for _t in range(topt + 8):
            if env.is_goal(s):
                break
            legal = env.legal(s)
            if not legal:
                break
            step = len(path) + 1
            txt = state_text(rec, path) + f"第{step}步: "
            with torch.no_grad():
                lg = batch_logits(model, tok, [txt], device)[0, i4]
            p = torch.softmax(lg, -1)
            pv = {a: float(p[k]) for k, a in enumerate(ACTIONS)}
            top = max(legal, key=lambda a: pv[a])

            keep = keep_actions(env, s)
            ok = int(top in keep)
            in_gold = on_gold(env, s, topt, step - 1)
            if not in_gold and first_off is None:
                first_off = step - 1        # 在第 step-1 步之后偏离

            rows.append({
                "sid": rec["sample_id"], "step": step,
                "on_gold": int(in_gold),
                "n_keep": len(keep), "ok": ok,
                "is_detour": int(step in gold_det),
                "p_top": round(pv[top], 4),
            })
            s = env.step(s, top)
            path.append((top, s))

        per.append({
            "sid": rec["sample_id"], "topt": topt,
            "n_steps": len(path),
            "success": int(env.is_goal(s) and len(path) == topt),
            "first_off_step": first_off,
            "first_off_is_detour": (int(first_off in gold_det)
                                    if first_off is not None else None),
        })
    return rows, per


def summarize(rows, per):
    def acc(sel):
        s = [r for r in rows if sel(r)]
        return (round(sum(r["ok"] for r in s) / max(len(s), 1), 4), len(s))

    a_on_forced = acc(lambda r: r["on_gold"] == 1 and r["n_keep"] <= 1)
    a_off_forced = acc(lambda r: r["on_gold"] == 0 and r["n_keep"] <= 1)
    a_on_all = acc(lambda r: r["on_gold"] == 1)
    a_off_all = acc(lambda r: r["on_gold"] == 0)
    a_on_det = acc(lambda r: r["on_gold"] == 1 and r["is_detour"] == 1)

    offs = [r["first_off_step"] for r in per if r["first_off_step"] is not None]
    off_det = sum(1 for r in per if r["first_off_is_detour"] == 1)
    off_non = sum(1 for r in per if r["first_off_is_detour"] == 0)
    return {
        "n_problems": len(per),
        "success": round(sum(r["success"] for r in per) / max(len(per), 1), 4),
        "step_acc_on_gold_forced": a_on_forced[0],
        "n_on_gold_forced": a_on_forced[1],
        "step_acc_off_gold_forced": a_off_forced[0],
        "n_off_gold_forced": a_off_forced[1],
        "step_acc_on_gold_all": a_on_all[0],
        "step_acc_off_gold_all": a_off_all[0],
        "step_acc_on_gold_detour": a_on_det[0],
        "n_on_gold_detour": a_on_det[1],
        "n_first_off": len(offs),
        "first_off_median_step": (sorted(offs)[len(offs) // 2] if offs else None),
        "first_off_at_detour": off_det,
        "first_off_at_normal": off_non,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--data", default="data/ood_len3")
    ap.add_argument("--split", default="ood_len3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs
            if r["split_role"] == args.split and r["family"] == "T1"]
    if args.limit:
        pool = pool[:args.limit]
    print(f"[offpath] pool={len(pool)}", flush=True)

    m = load_model(args.root, args.seed, "F0", args.device)
    tok = load_tok()
    aid = _a_ids(tok)
    rows, per = probe(m, tok, aid, pool, args.device)
    s = summarize(rows, per)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"root": args.root, "split": args.split, "summary": s,
               "per_problem": per}, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[offpath]", json.dumps(s, ensure_ascii=False), flush=True)
    print(f"[offpath] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
