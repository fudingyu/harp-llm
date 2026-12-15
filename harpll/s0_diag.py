# -*- coding: utf-8 -*-
"""Stage 0 诊断(2026-11-23 方案):跨 seed 覆盖 + 温度扫描 + BFS 前缀统计。

对 v8 的 ood_len∩T1(50 题):
  - 贪心 1 条;纯采样 k 条(可指定 temperature)
  - 逐样本保存:是否正确、解析步数、首次偏离最优的步号、最长合法最优前缀
  - 偏离判定只用环境(BFS 距离),不用 gold 路径:
      第 k 步位置 p_k 合法且 dist(p_k, goal) == T_opt - k
  - 逐题输出 c / pass@k / greedy_ok / 前缀分布

用法(VPS):
  python -m harpll.s0_diag --seed 20261113 --temps 1.0,0.85,0.7 \
      --k 64 --max-new 640 --out out_s0/s0_s13.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import deque

import torch

from .o1_gate2 import HF_DIR
from .o1_cot import _mk_prompt
from . import pilot as cpu_pilot
from .passk import load_model, pass_at_k, KS

STEP_RE = re.compile(r"第\s*(\d+)\s*步")
POS_RE = re.compile(r"走后位置\s*=\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")
ACT_RE = re.compile(r"第\s*\d+\s*步\s*[:：]\s*([UDLR])")
DELTA = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def bfs_dist(params):
    """从 goal 反推全图 BFS 距离;返回 (dist_map, T_opt)。"""
    w, h = params["w"], params["h"]
    obs = {tuple(x) for x in params["obstacles"]}
    goal = tuple(params["goal"])
    start = tuple(params["start"])
    dist = {goal: 0}
    q = deque([goal])
    while q:
        u = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v = (u[0] + dr, u[1] + dc)
            if 0 <= v[0] < h and 0 <= v[1] < w and v not in obs and v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist, dist.get(start)


def parse_t1(text, params, dist, topt):
    """解析 T1 步骤行;返回 (n_lines, first_bad, prefix_len, reason)。

    first_bad: 1-indexed 首个不满足"合法 + 仍可最优"的步;0=全程合法。
    prefix_len: first_bad-1(全程合法时=topt)。
    """
    lines = [l for l in text.split("\n") if STEP_RE.search(l)]
    prev = tuple(params["start"])
    for idx, line in enumerate(lines, 1):
        pm = POS_RE.search(line)
        if not pm:
            return len(lines), idx, idx - 1, "no_pos"
        r, c = int(pm.group(1)), int(pm.group(2))
        if not (0 <= r < params["h"] and 0 <= c < params["w"]):
            return len(lines), idx, idx - 1, "oob"
        if (r, c) in {tuple(x) for x in params["obstacles"]}:
            return len(lines), idx, idx - 1, "obstacle"
        if abs(r - prev[0]) + abs(c - prev[1]) != 1:
            return len(lines), idx, idx - 1, "not_adjacent"
        am = ACT_RE.search(line)
        if am and (r - prev[0], c - prev[1]) != DELTA[am.group(1)]:
            return len(lines), idx, idx - 1, "act_pos_mismatch"
        d = dist.get((r, c))
        if d is None or d != topt - idx:
            return len(lines), idx, idx - 1, "not_optimal"
        prev = (r, c)
    if len(lines) < topt:
        return len(lines), len(lines) + 1, len(lines), "incomplete"
    return len(lines), 0, len(lines), "ok"


@torch.no_grad()
def sample_problem_temp(m, tok, prompt, k, max_new, device, gen_batch, seed,
                        temp, top_p=1.0, top_k=0):
    torch.manual_seed(seed)
    ids = tok(prompt)["input_ids"]
    outs = [None] * k
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    old_side = tok.padding_side
    tok.padding_side = "left"
    eos = tok.eos_token_id
    try:
        for b0 in range(0, k, gen_batch):
            nb = min(gen_batch, k - b0)
            inp = torch.tensor([ids] * nb, device=device)
            att = torch.ones_like(inp)
            g = m.generate(input_ids=inp, attention_mask=att,
                           max_new_tokens=max_new,
                           do_sample=True, temperature=temp, top_p=top_p,
                           top_k=top_k, eos_token_id=eos, pad_token_id=eos)
            for j, row in enumerate(g[:, len(ids):].tolist()):
                if eos in row:
                    row = row[:row.index(eos) + 1]
                outs[b0 + j] = row
    finally:
        tok.padding_side = old_side
    return outs


@torch.no_grad()
def greedy_problem(m, tok, prompt, max_new, device):
    ids = tok(prompt)["input_ids"]
    eos = tok.eos_token_id
    g = m.generate(torch.tensor([ids], device=device),
                   max_new_tokens=max_new, do_sample=False,
                   eos_token_id=eos, pad_token_id=eos)[0].tolist()
    row = g[len(ids):]
    if eos in row:
        row = row[:row.index(eos) + 1]
    return row


def decode(tok, ids, eos):
    return tok.decode([t for t in ids if t != eos]).split("<|endoftext|>")[0]


def verify_text(rec, g):
    # 与 passk.py 一致: 同时剥离全角/半角冒号
    ans = g.split("答案")[-1].lstrip("：: \t")
    return bool(cpu_pilot.verify_answer(
        rec, cpu_pilot.parse_answer(rec["family"], ans)))


def split_ans(g):
    """返回 (mark, text): mark 0=无冒号, 1=半角, 2=全角; text 已去冒号空白。"""
    i = g.rfind("答案")
    if i < 0:
        return 0, ""
    u = g[i + 2:]
    mark = 0
    if u.startswith("："):
        mark = 2
        u = u[1:]
    elif u.startswith(":"):
        mark = 1
        u = u[1:]
    return mark, u.lstrip(":： \t")


def verify_fixed(rec, g):
    mark, ans = split_ans(g)
    cand = cpu_pilot.parse_answer(rec["family"], ans)
    return bool(cpu_pilot.verify_answer(rec, cand)), mark, len(cand) \
        if isinstance(cand, list) else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--root", default="v8",
                    help="ckpt 源: v8(历史缺省)或任意 root 目录(如 out_f2)")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--temps", default="1.0,0.85,0.7")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=640)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-text", action="store_true",
                    help="把样本文本存入 JSON(调试用,文件会变大)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    eos = tok.eos_token_id
    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs
            if r["split_role"] == "ood_len" and r["family"] == "T1"]
    if args.limit:
        pool = pool[:args.limit]
    print(f"[s0] seed={args.seed} pool={len(pool)} k={args.k} "
          f"temps={args.temps} device={device}", flush=True)

    m = load_model(args.root, args.lora_rank, device, args.seed)
    temps = [float(x) for x in args.temps.split(",")]
    for ti, temp in enumerate(temps):
        t00 = time.time()
        probs = []
        for pi, r in enumerate(pool):
            params = r["params"]
            dist, topt = bfs_dist(params)
            prompt = _mk_prompt(r, "cot")
            gens = sample_problem_temp(
                m, tok, prompt, args.k, args.max_new, device, args.gen_batch,
                args.seed * 100003 + pi * 17 + ti, temp)
            if temp == 1.0:
                gids = greedy_problem(m, tok, prompt, args.max_new, device)
                gtxt = decode(tok, gids, eos)
                gok_old = verify_text(r, gtxt)
                gok, gmark, gna = verify_fixed(r, gtxt)
                gbad = parse_t1(gtxt, params, dist, topt)
            else:
                gtxt = None
                gok_old = gok = gmark = gna = None
                gbad = (None, None, None, None)

            meta = []
            c = c_old = ha = hm = 0
            marks = {0: 0, 1: 0, 2: 0}
            prefs = []
            for ids in gens:
                g = decode(tok, ids, eos)
                ok_old = verify_text(r, g)
                ok, amark, na = verify_fixed(r, g)
                n, bad, pref, reason = parse_t1(g, params, dist, topt)
                c += int(ok)
                c_old += int(ok_old)
                marks[amark] += 1
                ha += int("答案" in g)
                hm += int(eos not in ids and len(ids) >= args.max_new)
                meta.append({"ok": int(ok), "ok_old": int(ok_old),
                             "mark": amark, "na": na,
                             "n": n, "bad": bad,
                             "pref": pref, "why": reason,
                             "text": g[:2000] if args.save_text else None})
                prefs.append(pref)
            curve = {str(k): round(pass_at_k(args.k, c, k), 4)
                     for k in KS if k <= args.k}
            curve_old = {str(k): round(pass_at_k(args.k, c_old, k), 4)
                         for k in KS if k <= args.k}
            fails = [x["pref"] for x in meta if not x["ok"]]
            probs.append({
                "sample_id": r["sample_id"], "template_id": r["template_id"],
                "T_opt": topt, "c": c, "c_old": c_old, "n": args.k,
                "pass_at_k": curve, "pass_at_k_old": curve_old,
                "has_ans": ha, "hit_max": hm, "ans_marks": marks,
                "greedy_ok": (None if gok is None else int(gok)),
                "greedy_ok_old": (None if gok_old is None else int(gok_old)),
                "greedy_mark": gmark, "greedy_na": gna,
                "greedy_bad": gbad[1],
                "greedy_pref": gbad[2],
                "greedy_text": gtxt[:2000] if args.save_text else None,
                "max_pref": max(prefs), "prefix_ge2": sum(p >= 2 for p in prefs),
                "prefix_ge5": sum(p >= 5 for p in prefs),
                "prefix_ge_half": sum(p >= topt // 2 for p in prefs),
                "fail_pref_median": (sorted(fails)[len(fails) // 2]
                                     if fails else None),
                "samples": meta,
            })
            if (pi + 1) % 10 == 0 or pi + 1 == len(pool):
                print(f"[s0] T={temp} {pi+1}/{len(pool)} "
                      f"({time.time()-t00:.0f}s)", flush=True)

        curve = {str(k): round(sum(p["pass_at_k"][str(k)] for p in probs)
                               / len(probs), 4)
                 for k in KS if k <= args.k}
        curve_old = {str(k): round(sum(p["pass_at_k_old"][str(k)]
                                       for p in probs) / len(probs), 4)
                     for k in KS if k <= args.k}
        marks = {0: 0, 1: 0, 2: 0}
        for p in probs:
            for kk, vv in p["ans_marks"].items():
                marks[int(kk)] += vv
        gvals = [p["greedy_ok"] for p in probs if p["greedy_ok"] is not None]
        gvals_old = [p["greedy_ok_old"] for p in probs
                     if p["greedy_ok_old"] is not None]
        out = {"ckpt": "v8", "seed": args.seed, "temp": temp, "k": args.k,
               "max_new": args.max_new, "n_problems": len(probs),
               "pass_at_k": curve, "pass_at_k_old": curve_old,
               "ans_marks": marks,
               "greedy_acc": (round(sum(gvals) / len(gvals), 4)
                              if gvals else None),
               "greedy_acc_old": (round(sum(gvals_old) / len(gvals_old), 4)
                                  if gvals_old else None),
               "problems": probs}
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        tag = args.out.replace(".json", f"_T{temp}.json")
        json.dump(out, open(tag, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"[s0] == seed{args.seed} T={temp} pass@k={curve} "
              f"greedy={out['greedy_acc']} -> {tag}", flush=True)

    print(f"[s0] done seed={args.seed}", flush=True)


if __name__ == "__main__":
    main()
