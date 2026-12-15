# -*- coding: utf-8 -*-
"""脱轨探针:测"第一次不保距"发生在哪一步、发生在什么类型的步上。

动机(2026-12-03):
  `eval_greedy` 的 top1_opt 是**局部**口径 —— 只要该步缩短"当前状态到目标"的
  BFS 距离就算对。轨迹一旦脱轨,之后每步仍可继续缩短距离,于是**脱轨后的步
  大量计入 top1_opt**。⇒ top1_opt 对脱轨不敏感,不能用来解释 success。

  真正决定 success 的是"第一次不保距"的位置与类型:
    - 类型 forced:该状态下**只有 1 个**保距动作(其余都脱轨) ⇒ 纯能力失败
    - 类型 choice:该状态下有 ≥2 个保距动作,模型选错 ⇒ 决策/表示失败
  两种失败对应完全不同的干预方向,必须先分开。

用法(VPS):
  python -m harpll.derail_probe --root out_k/best --seed 20261113 \
      --data data/ood_len3 --split ood_len3 --out out/diag/derail_best.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .t1_value import (load_model, load_tok, _a_ids, T1Env, state_text,
                       ACTIONS, DMAP)
from .train_t3_grpo import batch_logits, idx4_tensor


def _geo(env, s, act, keep):
    """给一个 forced 步打几何标签,用于判断"错误集中在哪种局部结构"。"""
    r, c, hs = s
    dr, dc = DMAP[act]
    nr, nc = r + dr, c + dc
    w, h = env.w, env.h
    # 该状态的"自由邻居数"(不含来路),越低越像走廊
    free = len(env.legal(s))
    # 落点贴边?
    edge = int(nr in (0, h - 1) or nc in (0, w - 1))
    # 落点相邻障碍数
    adj_obs = sum(1 for a2 in ACTIONS
                  if (nr + DMAP[a2][0], nc + DMAP[a2][1]) in env.obs)
    # 是否门相关状态
    gate = int(bool(env.gate))
    on_switch = int(bool(env.gate) and (r, c) == env.sw)
    # 该步是"转弯"还是"直行":看落点之后保距方向与本次方向是否一致
    turn = None
    try:
        nxt = [a2 for a2 in env.legal((nr, nc, hs or on_switch))
               if (lambda d2: d2 is not None and d2 == env.bfs((nr, nc, hs)) - 1)
               (env.bfs(env.step((nr, nc, hs or on_switch), a2)))]
        turn = int(bool(nxt) and act not in nxt)
    except Exception:
        turn = None
    return {"free": free, "edge": edge, "adj_obs": adj_obs,
            "gate": gate, "turn": turn}


def _man(env, s):
    """曼哈顿距离(到目标)。与 BFS 距离不同:无视障碍,会"看似靠近"其实绕远。"""
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def _conflict(env, s, keep):
    """冲突步判定(2026-12-03 晚,决定 S4 生死的那个量)。

    **冲突步** = 存在"曼哈顿递减但并非保距"的合法动作。
    即:模型若用曼哈顿贪心,会选错。这是"启发式与 BFS 不一致"的局部结构。

    返回值三种:
      "conflict"      : 有 ≥1 个曼哈顿递减动作,且其中不含唯一保距动作
      "conflict_multi": 有 ≥2 个曼哈顿递减动作(含保距动作,但有诱惑)
      "detour"        : 没有任何曼哈顿递减动作(正解必须走远) —— **不算冲突**
      "plain"         : 曼哈顿递减动作恰好就是唯一保距动作(启发式与 BFS 一致)

    注意 detour 与 plain 都是"曼哈顿与 BFS 一致或不冲突"的情形,
    区别只在于正解是走远还是走近。**分析 q_f 时应把 detour 单列**,
    因为它是最难的一类(无任何曼哈顿信号可用)。
    """
    cur = _man(env, s)
    md = [a for a in env.legal(s) if _man(env, env.step(s, a)) == cur - 1]
    if not md:
        return "detour", md
    if set(md) == {keep}:
        return "plain", md
    if len(md) > 1:
        return "conflict_multi", md
    return "conflict", md


def probe(model, tok, aid, pool, device, max_steps=None):
    """逐题贪心 rollout,记录首次脱轨的位置/类型。

    2026-12-03 晚新增落盘(决定 S4 生死 + 探针输入):
      p_all4  : 四个动作(U/D/L/R)的完整概率向量,便于离线做任何分层分析
      p_keep  : 保距动作的概率之和(choice 步是多个之和);**这是"模型给正确答案多少概率"**
      conflict: 冲突步类型(见 _conflict),仅对 forced 步有意义
      rem_bfs : 当前状态到目标的 BFS 距离(剩余距离)
    """
    envs = [T1Env(r["params"]) for r in pool]
    states = [e.init_state() for e in envs]
    paths = [[] for _ in pool]
    topts = [e.bfs(s) for e, s in zip(envs, states)]
    rows = []
    i4 = idx4_tensor(aid, device)
    active = [i for i in range(len(pool)) if topts[i] is not None]
    maxT = max((topts[i] or 0) + 8 for i in active) if active else 0
    for _t in range(maxT):
        batch = []
        for i in active:
            e, s, L = envs[i], states[i], len(paths[i])
            if L >= topts[i] or not e.legal(s):
                continue
            batch.append(i)
        active = batch
        if not batch:
            break
        texts = [state_text(pool[i], paths[i]) + f"第{len(paths[i]) + 1}步: "
                 for i in batch]
        with torch.no_grad():
            lg = batch_logits(model, tok, texts, device)
            p4 = torch.softmax(lg[:, i4], -1)
        for b, i in enumerate(batch):
            e, s = envs[i], states[i]
            legal = e.legal(s)
            pv = {a: float(p4[b, k]) for k, a in enumerate(ACTIONS)}
            top = max(legal, key=lambda a: pv[a])
            dcur = e.bfs(s)
            # 保距动作集合(该状态下的"正确"动作)
            keep = [a for a in legal
                    if (lambda d2: d2 is not None and d2 == dcur - 1)
                    (e.bfs(e.step(s, a)))]
            rec_row = {
                "sid": pool[i]["sample_id"], "step": len(paths[i]) + 1,
                "topt": topts[i], "action": top,
                "n_keep": len(keep), "keep": keep,
                "ok": int(top in keep),
                "p_top": round(pv[top], 5),
                # --- 新增 ---
                "p_all4": {a: round(pv[a], 5) for a in ACTIONS},
                "p_keep": round(sum(pv[a] for a in keep), 5),
                "rem_bfs": dcur,
                "n_legal": len(legal),
            }
            if len(keep) == 1:
                rec_row["geo"] = _geo(e, s, keep[0], keep)
                ctype, md = _conflict(e, s, keep[0])
                rec_row["conflict"] = ctype
                rec_row["man_dec"] = md
                # 模型选错时,它选的动作相对唯一正解是什么关系
                if top != keep[0]:
                    rec_row["wrong_act"] = top
                    rec_row["wrong_legal"] = int(top in legal)
                    rec_row["wrong_is_man_dec"] = int(top in md)
            rows.append(rec_row)
            s2 = e.step(s, top)
            states[i] = s2
            paths[i].append((top, s2))

    # 汇总:每题首次脱轨
    per = []
    for i, rec in enumerate(pool):
        mine = [r for r in rows if r["sid"] == rec["sample_id"]]
        first_bad = next((r for r in mine if not r["ok"]), None)
        per.append({
            "sid": rec["sample_id"], "topt": topts[i],
            "n_steps": len(mine),
            "success": int(first_bad is None and topts[i] is not None
                           and len(mine) == topts[i]),
            "derail_step": (first_bad["step"] if first_bad else None),
            "derail_forced": (int(first_bad["n_keep"] <= 1)
                              if first_bad else None),
            "derail_n_keep": (first_bad["n_keep"] if first_bad else None),
            "derail_act": (first_bad["action"] if first_bad else None),
            "derail_p": (first_bad["p_top"] if first_bad else None),
            "derail_p_keep": (first_bad.get("p_keep") if first_bad else None),
            "derail_conflict": (first_bad.get("conflict") if first_bad else None),
        })
    return rows, per


def _onpath_stats(per, rows):
    """**正确口径**:只统计"首次错误之前"的步。

    为什么必须这样(2026-12-03 的第 6 次口径错误):
      `step_acc_forced` 的分母含**脱轨后的游荡步**。一题脱轨后,贪心继续走到
      topt+8,产生大量错误步,把 forced 正确率从真实的 0.962 稀释到 0.715。
      ⇒ 所有"每步正确率"必须限定在 gold 路径上(on-path)。

    同时按**冲突步**分层 —— 这是本轮找到的唯一有强信号的局部结构
    (冲突 8.70% vs 非冲突 0.85%,Fisher p=9.5e-08)。
    """
    out = {}
    # 每题的首次脱轨步;on-path = step < derail_step(或全部,若未脱轨)
    derail_at = {p["sid"]: p["derail_step"] for p in per}

    def onpath(r):
        ds = derail_at.get(r["sid"])
        return ds is None or r["step"] < ds

    # 脱轨那一步本身也算"第一次错",单独计
    def is_first_err(r):
        return derail_at.get(r["sid"]) == r["step"]

    def bucket(name, sel):
        s = [r for r in rows if sel(r)]
        if not s:
            return {"n": 0, "err": 0, "acc": None}
        e = sum(1 for r in s if not r["ok"])
        return {"n": len(s), "err": e, "acc": round(1 - e / len(s), 4)}

    # --- 分步型 + 分冲突类型 ---
    for nk, tag in [(1, "forced"), (None, "choice")]:
        def sel_ok(r, nk=nk):
            return onpath(r) and ((r["n_keep"] == 1) if nk == 1
                                  else (r["n_keep"] > 1))
        # on-path 步 + 该题脱轨步(若是这一类)
        def sel_all(r, nk=nk):
            if not (is_first_err(r) or onpath(r)):
                return False
            return (r["n_keep"] == 1) if nk == 1 else (r["n_keep"] > 1)
        out[f"onpath_{tag}"] = bucket(tag, sel_all)

    # --- forced 步再按 conflict 三分 ---
    for ctype in ["conflict", "conflict_multi", "detour", "plain"]:
        out[f"onpath_forced_{ctype}"] = bucket(
            ctype, lambda r, c=ctype: (is_first_err(r) or onpath(r))
            and r["n_keep"] == 1 and r.get("conflict") == c)

    # --- 合并"冲突"(conflict + conflict_multi)vs "非冲突"(detour + plain) ---
    out["onpath_forced_conflict_any"] = bucket(
        "conf", lambda r: (is_first_err(r) or onpath(r)) and r["n_keep"] == 1
        and r.get("conflict") in ("conflict", "conflict_multi"))
    out["onpath_forced_nonconflict"] = bucket(
        "non", lambda r: (is_first_err(r) or onpath(r)) and r["n_keep"] == 1
        and r.get("conflict") in ("detour", "plain"))

    # --- 冲突步内:选错时有多少是"选了曼哈顿递减动作" ---
    cerr = [r for r in rows if r["n_keep"] == 1 and not r["ok"]
            and r.get("conflict") in ("conflict", "conflict_multi")]
    out["conflict_err_total"] = len(cerr)
    out["conflict_err_chose_man_dec"] = sum(
        1 for r in cerr if r.get("wrong_is_man_dec"))

    # --- p_keep 分布(冲突步 vs 非冲突步),供"覆盖 vs 回退"判别 ---
    def pstats(sel):
        v = sorted(r["p_keep"] for r in rows if sel(r))
        if not v:
            return None
        m = len(v) // 2
        return {"n": len(v), "median": round(v[m], 4),
                "q25": round(v[len(v) // 4], 4),
                "q75": round(v[3 * len(v) // 4], 4),
                "lt_0.10": sum(1 for x in v if x < 0.10),
                "lt_0.30": sum(1 for x in v if x < 0.30)}
    out["p_keep_conflict_err"] = pstats(
        lambda r: r["n_keep"] == 1 and not r["ok"]
        and r.get("conflict") in ("conflict", "conflict_multi"))
    out["p_keep_conflict_ok"] = pstats(
        lambda r: r["n_keep"] == 1 and r["ok"]
        and r.get("conflict") in ("conflict", "conflict_multi"))
    return out


def summarize(per, rows):
    ok = [r for r in per if r["topt"]]
    derailed = [r for r in ok if r["derail_step"] is not None]
    forced = [r for r in derailed if r["derail_forced"]]
    choice = [r for r in derailed if r["derail_forced"] == 0]
    Ls = [r["topt"] for r in ok]
    meanL = sum(Ls) / max(len(Ls), 1)

    # 脱轨位置分布(按相对位置分箱)
    bins = {"0-10%": 0, "10-30%": 0, "30-60%": 0, "60-90%": 0, "90-100%": 0}
    for r in derailed:
        f = (r["derail_step"] - 1) / max(r["topt"], 1)
        k = ("0-10%" if f < 0.10 else "10-30%" if f < 0.30 else
             "30-60%" if f < 0.60 else "60-90%" if f < 0.90 else "90-100%")
        bins[k] += 1

    # 步级:forced 步 vs choice 步的正确率
    def acc(sel):
        s = [r for r in rows if sel(r)]
        return (round(sum(r["ok"] for r in s) / max(len(s), 1), 4), len(s))
    a_forced = acc(lambda r: r["n_keep"] <= 1)
    a_choice = acc(lambda r: r["n_keep"] > 1)

    # forced 步错误的几何分层:哪些局部结构上模型读错
    f_rows = [r for r in rows if r["n_keep"] == 1 and "geo" in r]
    geo_stats = {}
    for key, fn in [
        ("free==1(死胡同/走廊尽头)", lambda g: g["free"] == 1),
        ("free==2(走廊)", lambda g: g["free"] == 2),
        ("free>=3(开阔)", lambda g: g["free"] >= 3),
        ("落点贴边", lambda g: g["edge"] == 1),
        ("落点邻障碍>=2", lambda g: g["adj_obs"] >= 2),
        ("下一步须转弯", lambda g: g["turn"] == 1),
        ("下一步直行", lambda g: g["turn"] == 0),
        ("有门", lambda g: g["gate"] == 1),
    ]:
        sel = [r for r in f_rows if fn(r["geo"])]
        geo_stats[key] = {
            "n": len(sel),
            "acc": round(sum(r["ok"] for r in sel) / max(len(sel), 1), 4),
            "n_err": sum(1 for r in sel if not r["ok"]),
        }
    return {
        "n_problems": len(ok),
        "mean_topt": round(meanL, 2),
        "success": round(sum(r["success"] for r in ok) / max(len(ok), 1), 4),
        "n_derailed": len(derailed),
        "derail_at_forced": len(forced),
        "derail_at_choice": len(choice),
        "derail_pos_bins": bins,
        "step_acc_forced": a_forced[0], "n_forced_steps": a_forced[1],
        "step_acc_choice": a_choice[0], "n_choice_steps": a_choice[1],
        "median_derail_step": (sorted(r["derail_step"] for r in derailed)
                               [len(derailed) // 2] if derailed else None),
        "forced_geo": geo_stats,
        "forced_err_total": sum(1 for r in f_rows if not r["ok"]),
        # --- 正确口径(2026-12-03 晚新增):on-path + 冲突步分层 ---
        "onpath": _onpath_stats(per, rows),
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
    print(f"[derail] root={args.root} split={args.split} n={len(pool)}",
          flush=True)

    m = load_model(args.root, args.seed, "F0", args.device)
    tok = load_tok()
    aid = _a_ids(tok)
    rows, per = probe(m, tok, aid, pool, args.device)
    s = summarize(per, rows)
    out = {"root": args.root, "split": args.split, "summary": s,
           "per_problem": per}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("[derail]", json.dumps(s, ensure_ascii=False), flush=True)
    print(f"[derail] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
