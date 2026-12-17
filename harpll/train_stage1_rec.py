# -*- coding: utf-8 -*-
"""Stage 1 (S1-REC) 训练与三朝向自由走步评测。

用法（VPS）:
  python -m harpll.train_stage1_rec --k-loops 1 --data data/mix_M50_d4_g2d \
      --out out_s1_rec/k1 --enforce-l0-gate
  python -m harpll.train_stage1_rec --k-loops 4 --data data/mix_M50_d4_g2d \
      --out out_s1_rec/k4
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harpll.stage1_grid import build_stage1_dataset, encode_state
from harpll.stage1_rec_model import Stage1RecTransformer
from harpll.t1_value import ACTIONS, T1Env

BANDS = (
    ("in", "ood_len"),
    ("mid", "ood_len2"),
    ("deep", "ood_len3"),
)
MAX_STEPS = 120


def _git_short_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def compute_ce_margin_loss(
    z4: torch.Tensor,
    gold: torch.Tensor,
    star_mask: torch.Tensor,
    bad_mask: torch.Tensor,
    gamma: float = 2.0,
    lam: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CE(z4, gold) + lam * L_margin(z4, A*, A_bad; gamma)。"""
    ce = F.cross_entropy(z4, gold)
    diff = z4.unsqueeze(2) - z4.unsqueeze(1)  # (B, 4, 4): z_star - z_bad
    pair_mask = (star_mask.unsqueeze(2) & bad_mask.unsqueeze(1)).float()
    pair_cnt = pair_mask.sum(dim=(1, 2))
    hinge_vec = (F.relu(gamma - diff) * pair_mask).sum(dim=(1, 2)) / pair_cnt.clamp(min=1.0)
    hinge = hinge_vec.mean()
    return ce + lam * hinge, ce, hinge


@torch.no_grad()
def eval_val_step_acc(
    model: Stage1RecTransformer,
    val_data: dict[str, np.ndarray],
    device: str,
    batch_size: int = 128,
    gamma: float = 2.0,
    lam: float = 0.5,
    amp_dtype: torch.dtype | None = None,
) -> dict:
    """在防泄露 iid_val 单步集上测合法动作内 argmax 最优率与 loss。"""
    was_training = model.training
    model.eval()
    n = len(val_data["gold"])
    if n == 0:
        if was_training:
            model.train()
        return {"n": 0, "step_opt": 0.0, "loss": 0.0, "ce": 0.0, "hinge": 0.0}

    ok_cnt = 0
    loss_sum = ce_sum = hi_sum = 0.0
    for i0 in range(0, n, batch_size):
        sl = slice(i0, i0 + batch_size)
        ids = torch.from_numpy(val_data["ids"][sl]).to(device=device, dtype=torch.long)
        gold = torch.from_numpy(val_data["gold"][sl]).to(device=device, dtype=torch.long)
        star = torch.from_numpy(val_data["star_mask"][sl]).to(device=device)
        bad = torch.from_numpy(val_data["bad_mask"][sl]).to(device=device)
        legal = torch.from_numpy(val_data["legal_mask"][sl]).to(device=device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            z4 = model(ids)
        loss, ce, hi = compute_ce_margin_loss(z4, gold, star, bad, gamma=gamma, lam=lam)
        pred = z4.masked_fill(~legal, -1e9).argmax(dim=-1)
        ok_cnt += int(star[torch.arange(len(gold), device=device), pred].sum().item())
        bs = len(gold)
        loss_sum += float(loss) * bs
        ce_sum += float(ce) * bs
        hi_sum += float(hi) * bs

    if was_training:
        model.train()
    return {
        "n": int(n),
        "step_opt": round(ok_cnt / n, 4),
        "loss": round(loss_sum / n, 4),
        "ce": round(ce_sum / n, 4),
        "hinge": round(hi_sum / n, 4),
    }


def _manh(env: T1Env, s: tuple[int, int, bool]) -> int:
    return abs(s[0] - env.goal[0]) + abs(s[1] - env.goal[1])


def _max_manh_dec_len(env: T1Env) -> dict[tuple[int, int, bool], int]:
    """返回惰性缓存字典；计算从状态 t 出发纯曼哈顿严格递减最长路径长 L(t)。"""
    memo: dict[tuple[int, int, bool], int] = {}

    def depth_of(st: tuple[int, int, bool]) -> int:
        if st in memo:
            return memo[st]
        if env.is_goal(st):
            memo[st] = 0
            return 0
        m0 = _manh(env, st)
        best = 0
        for a in env.legal(st):
            nxt = env.step(st, a)
            if _manh(env, nxt) < m0:
                best = max(best, 1 + depth_of(nxt))
        memo[st] = best
        return best

    return depth_of  # type: ignore[return-value]


def _diagnose_trajectory(rec: dict, states: list[tuple[int, int, bool]], actions: list[str]) -> dict:
    """离线诊断单条自由走步轨迹：首次偏离步与诱饵识破按深度分桶（不参与选步）。"""
    env = T1Env(rec["params"])
    d_cache: dict[tuple[int, int, bool], int | None] = {}

    def dist(st):
        if st not in d_cache:
            d_cache[st] = env.bfs(st)
        return d_cache[st]

    l_fn = _max_manh_dec_len(env)
    first_err = None
    good_until = len(actions)
    for i, st in enumerate(states[:-1]):
        d_cur = dist(st)
        d_nxt = dist(states[i + 1])
        if d_cur is None or d_nxt is None or d_nxt != d_cur - 1:
            first_err = i + 1
            good_until = i  # 含第 i 步（首次偏离前一步）作为考察诱饵的终点
            break

    baits = {"1-4": [0, 0], "5-8": [0, 0], "9+": [0, 0]}  # [n_total, n_ok]
    limit_idx = min(good_until, len(actions) - 1) if actions else -1
    for i in range(limit_idx + 1):
        s = states[i]
        d_cur = dist(s)
        if d_cur is None:
            continue
        m0 = _manh(env, s)
        bait_depths = []
        for a in env.legal(s):
            ns = env.step(s, a)
            if _manh(env, ns) < m0:
                dn = dist(ns)
                if dn is None or dn != d_cur - 1:
                    bait_depths.append(1 + l_fn(ns))
        if not bait_depths:
            continue
        dep = max(bait_depths)
        bkey = "1-4" if dep <= 4 else ("5-8" if dep <= 8 else "9+")
        d_chosen = dist(states[i + 1])
        ok = int(d_chosen is not None and d_chosen == d_cur - 1)
        baits[bkey][0] += 1
        baits[bkey][1] += ok

    return {
        "first_err": first_err,
        "opt_steps_before_err": good_until if first_err is not None else len(actions),
        "baits": baits,
    }


@torch.no_grad()
def eval_band(
    model: Stage1RecTransformer,
    pool: list[dict],
    band: str,
    device: str,
    amp_dtype: torch.dtype | None = None,
) -> dict:
    """批量锁步自由走步（零表/零 BFS/零 visited 记忆过滤）。"""
    was_training = model.training
    model.eval()
    n = len(pool)
    envs = [T1Env(r["params"]) for r in pool]
    states = [e.init_state() for e in envs]
    traj_states = [[s] for s in states]
    traj_acts: list[list[str]] = [[] for _ in pool]
    seen_states = [{s} for s in states]
    loop_locked = [False] * n
    done = [False] * n

    for _step in range(MAX_STEPS):
        active = [
            i for i in range(n)
            if not done[i] and not envs[i].is_goal(states[i]) and envs[i].legal(states[i])
        ]
        for i in range(n):
            if not done[i] and (envs[i].is_goal(states[i]) or not envs[i].legal(states[i])):
                done[i] = True
        if not active:
            break

        batch_ids = [encode_state(pool[i]["params"], states[i]) for i in active]
        ids_t = torch.tensor(batch_ids, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            z4 = model(ids_t)
        z4_cpu = z4.float().cpu().tolist()

        for row_idx, i in enumerate(active):
            legal = envs[i].legal(states[i])
            scores = z4_cpu[row_idx]
            chosen = max(legal, key=lambda a: scores[ACTIONS.index(a)])
            ns = envs[i].step(states[i], chosen)
            if ns in seen_states[i]:
                loop_locked[i] = True
            seen_states[i].add(ns)
            states[i] = ns
            traj_states[i].append(ns)
            traj_acts[i].append(chosen)
            if envs[i].is_goal(ns):
                done[i] = True

    by_tmpl = collections.defaultdict(lambda: [0, 0])
    free = []
    bait_agg = {"1-4": [0, 0], "5-8": [0, 0], "9+": [0, 0]}
    first_errs = []
    tot_opt_steps = tot_eval_steps = 0
    hit_max = 0

    for i, r in enumerate(pool):
        topt = len(r["answer"]["actions"])
        acts = traj_acts[i]
        ok = int(envs[i].is_goal(states[i]) and len(acts) == topt)
        if not ok and len(acts) >= MAX_STEPS:
            hit_max += 1
        tmpl = r.get("template_id", "unknown")
        by_tmpl[tmpl][1] += 1
        by_tmpl[tmpl][0] += ok

        diag = _diagnose_trajectory(r, traj_states[i], acts)
        if diag["first_err"] is not None:
            first_errs.append(diag["first_err"])
        tot_opt_steps += diag["opt_steps_before_err"]
        tot_eval_steps += min(len(acts), diag["opt_steps_before_err"] + (1 if diag["first_err"] else 0))
        for bk in ("1-4", "5-8", "9+"):
            bait_agg[bk][0] += diag["baits"][bk][0]
            bait_agg[bk][1] += diag["baits"][bk][1]

        free.append({
            "sample_id": r["sample_id"],
            "template_id": tmpl,
            "topt": topt,
            "steps": len(acts),
            "ok": ok,
            "first_err": diag["first_err"],
            "loop_locked": loop_locked[i],
        })

    non_gate_ok = sum(v[0] for k, v in by_tmpl.items() if "gate" not in k.lower() and "keydoor" not in k.lower())
    non_gate_tot = sum(v[1] for k, v in by_tmpl.items() if "gate" not in k.lower() and "keydoor" not in k.lower())
    n_ok = sum(x["ok"] for x in free)
    first_errs_sorted = sorted(first_errs)
    first_err_med = first_errs_sorted[len(first_errs_sorted) // 2] if first_errs_sorted else None

    bait_rates = {}
    for bk, (btot, bok) in bait_agg.items():
        bait_rates[bk] = {
            "ok": bok,
            "n": btot,
            "rate": round(bok / btot, 4) if btot else None,
        }

    if was_training:
        model.train()
    return {
        "band": band,
        "ok": n_ok,
        "total": n,
        "acc": round(n_ok / n, 4) if n else 0.0,
        "non_gate_ok": non_gate_ok,
        "non_gate_total": non_gate_tot,
        "by_template": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_tmpl.items())},
        "hit_max_steps": hit_max,
        "loop_locked": sum(loop_locked),
        "prefix_step_opt": round(tot_opt_steps / tot_eval_steps, 4) if tot_eval_steps else 1.0,
        "first_err_med": first_err_med,
        "bait_by_depth": bait_rates,
        "free": free,
    }


def _load_eval_pool(data_dir: str, split_role: str, limit: int = 0) -> list[dict]:
    fp = os.path.join(data_dir, "samples.jsonl") if os.path.isdir(data_dir) else data_dir
    with open(fp, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    pool = [
        r for r in recs
        if r.get("family") == "T1"
        and r.get("split_role") == split_role
        and not (r.get("answer") or {}).get("unreachable")
    ]
    return pool[:limit] if limit > 0 else pool


def parse_eval_specs(spec_str: str) -> list[tuple[str, str]]:
    out = []
    for item in spec_str.split(","):
        item = item.strip()
        if not item:
            continue
        name, ddir = item.split("=", 1)
        out.append((name.strip(), ddir.strip()))
    return out


def run_eval_suite(
    model: Stage1RecTransformer,
    eval_specs: list[tuple[str, str]],
    out_dir: str,
    tag: str,
    device: str,
    limit: int = 0,
    amp_dtype: torch.dtype | None = None,
    meta_extra: dict | None = None,
) -> dict:
    results = {}
    for ori_name, ddir in eval_specs:
        if not os.path.exists(ddir):
            print(f"[s1eval] 跳过不存在评测目录: {ori_name}={ddir}", flush=True)
            continue
        ori_res = {}
        for band, split_role in BANDS:
            pool = _load_eval_pool(ddir, split_role, limit=limit)
            if not pool:
                continue
            res = eval_band(model, pool, band, device=device, amp_dtype=amp_dtype)
            payload = {
                "provenance": {
                    "tag": tag,
                    "orientation": ori_name,
                    "data_dir": ddir,
                    "split_role": split_role,
                    "git_commit": _git_short_head(),
                    "k_loops": model.k_loops,
                    "param_count": model.count_params(),
                    **(meta_extra or {}),
                },
                **{k: v for k, v in res.items() if k != "free"},
                "free": res["free"],
            }
            out_fp = os.path.join(out_dir, f"s1rec_{tag}_{ori_name}_{band}.json")
            os.makedirs(out_dir, exist_ok=True)
            with open(out_fp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            b9 = res["bait_by_depth"]["9+"]
            print(
                f"[s1:{tag}:{ori_name}:{band}] {res['ok']}/{res['total']} "
                f"(non_gate {res['non_gate_ok']}/{res['non_gate_total']}) "
                f"bait9+={b9['ok']}/{b9['n']} lock={res['loop_locked']} -> {out_fp}",
                flush=True,
            )
            ori_res[band] = {k: v for k, v in res.items() if k != "free"}
        results[ori_name] = ori_res
    return results


def train_and_eval(args) -> int:
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    use_bf16 = (device.startswith("cuda") and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else None

    torch.manual_seed(args.seed)
    np_rng = np.random.default_rng(args.seed)

    model = Stage1RecTransformer(
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_heads=args.n_heads,
        k_loops=args.k_loops,
        gate_init=args.gate_init,
    ).to(device)
    n_par = model.count_params()
    git_head = _git_short_head()
    print(
        f"[s1:init] k_loops={args.k_loops} params={n_par:,} ({n_par / 1e6:.2f}M) "
        f"device={device} bf16={use_bf16} git={git_head}",
        flush=True,
    )

    os.makedirs(args.out, exist_ok=True)
    best_val_opt = None

    if not args.eval_only:
        ds = build_stage1_dataset(args.data, seed=args.seed, val_ratio=args.val_ratio)
        tr = ds["train"]
        va = ds["val"]
        print(f"[s1:data] {ds['meta']}", flush=True)

        n_tr = len(tr["gold"])
        micro = args.micro_batch if args.micro_batch > 0 else args.batch_size
        accum = max(1, (args.batch_size + micro - 1) // micro)
        steps_per_ep = max(1, (n_tr + args.batch_size - 1) // args.batch_size)
        total_opt_steps = max(1, args.epochs * steps_per_ep)
        warmup_steps = max(1, int(round(0.05 * total_opt_steps)))

        opt = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=args.weight_decay,
        )

        def _lr_at(step_i: int) -> float:
            if step_i < warmup_steps:
                return args.lr * float(step_i + 1) / float(warmup_steps)
            prog = min(1.0, float(step_i - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
            min_lr = args.lr * 0.1
            return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))

        t0 = time.time()
        opt_step = 0
        best_val_opt = -1.0
        train_log = []

        for ep in range(args.epochs):
            model.train()
            perm = np_rng.permutation(n_tr)
            opt.zero_grad()
            acc_cnt = 0
            ep_loss = []
            done_early = False

            for bi, i0 in enumerate(range(0, n_tr, micro)):
                idx = perm[i0:i0 + micro]
                ids = torch.from_numpy(tr["ids"][idx]).to(device=device, dtype=torch.long)
                gold = torch.from_numpy(tr["gold"][idx]).to(device=device, dtype=torch.long)
                star = torch.from_numpy(tr["star_mask"][idx]).to(device=device)
                bad = torch.from_numpy(tr["bad_mask"][idx]).to(device=device)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    z4 = model(ids)
                loss, ce, hi = compute_ce_margin_loss(
                    z4, gold, star, bad, gamma=args.margin_gamma, lam=args.margin_lambda
                )
                loss_val = float(loss.detach())
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"NaN/Inf loss @ K={args.k_loops} ep={ep + 1} bi={bi}")

                (loss / accum).backward()
                ep_loss.append(loss_val)
                acc_cnt += 1

                if acc_cnt >= accum or i0 + micro >= n_tr:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    lr_now = _lr_at(opt_step)
                    for gp in opt.param_groups:
                        gp["lr"] = lr_now
                    opt.step()
                    opt.zero_grad()
                    opt_step += 1
                    acc_cnt = 0
                    if args.max_steps and opt_step >= args.max_steps:
                        done_early = True
                        break

            val_m = eval_val_step_acc(
                model, va, device=device, batch_size=max(64, micro),
                gamma=args.margin_gamma, lam=args.margin_lambda, amp_dtype=amp_dtype,
            )
            gs = model.gate_stats()
            ep_entry = {
                "ep": ep + 1,
                "opt_step": opt_step,
                "train_loss": round(float(np.mean(ep_loss)), 4),
                "val": val_m,
                "gate": gs,
                "sec": round(time.time() - t0, 1),
            }
            train_log.append(ep_entry)
            print(
                f"[s1:K{args.k_loops}] ep{ep + 1}/{args.epochs} "
                f"tr_loss={ep_entry['train_loss']:.4f} val_opt={val_m['step_opt']:.4f} "
                f"val_loss={val_m['loss']:.4f} gate={gs['tanh_abs_mean']:.4f} ({ep_entry['sec']}s)",
                flush=True,
            )
            if val_m["step_opt"] >= best_val_opt:
                best_val_opt = val_m["step_opt"]
                torch.save(
                    {"model": model.state_dict(), "args": vars(args), "val": val_m, "git_commit": git_head},
                    os.path.join(args.out, "best_model.pt"),
                )
            if done_early:
                break

        torch.save(
            {"model": model.state_dict(), "args": vars(args), "git_commit": git_head},
            os.path.join(args.out, "last_model.pt"),
        )
        with open(os.path.join(args.out, "train_log.json"), "w", encoding="utf-8") as f:
            json.dump({"meta": ds["meta"], "log": train_log, "best_val_opt": best_val_opt}, f, ensure_ascii=False, indent=2)
    else:
        ckpt_path = args.ckpt or os.path.join(args.out, "best_model.pt")
        ck = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ck["model"])
        best_val_opt = (ck.get("val") or {}).get("step_opt")
        print(f"[s1:eval_only] loaded {ckpt_path} (val_opt={best_val_opt})", flush=True)

    # 评测（默认用 best_model.pt 若存在）
    best_ckpt = os.path.join(args.out, "best_model.pt")
    if not args.eval_only and os.path.exists(best_ckpt) and not args.eval_last:
        ck = torch.load(best_ckpt, map_location="cpu")
        model.load_state_dict(ck["model"])

    eval_specs = parse_eval_specs(args.eval_specs)
    tag = args.tag or f"k{args.k_loops}"
    limit = args.limit or (3 if args.smoke else 0)
    eval_out = args.eval_out or args.out
    summary = run_eval_suite(
        model, eval_specs, eval_out, tag=tag, device=device, limit=limit,
        amp_dtype=amp_dtype, meta_extra={"seed": args.seed, "best_val_opt": best_val_opt},
    )
    summary_fp = os.path.join(eval_out, f"s1rec_{tag}_summary.json")
    with open(summary_fp, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tag": tag,
                "k_loops": args.k_loops,
                "seed": args.seed,
                "param_count": n_par,
                "git_commit": git_head,
                "best_val_opt": best_val_opt,
                "gate_stats": model.gate_stats(),
                "results": summary,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    if args.enforce_l0_gate:
        orig_in = (summary.get("orig") or {}).get("in") or {}
        in_ok = int(orig_in.get("ok", 0))
        in_tot = int(orig_in.get("total", 0))
        l0_val_ok = (best_val_opt is not None and best_val_opt >= args.l0_val_min)
        l0_in_ok = (in_tot > 0 and (in_ok / in_tot) >= args.l0_in_min)
        print(
            f"[s1:L0] val_opt={best_val_opt} (>={args.l0_val_min}: {l0_val_ok}) | "
            f"orig_in={in_ok}/{in_tot} (>={args.l0_in_min}: {l0_in_ok})",
            flush=True,
        )
        # 只对 val_opt 硬退出：val>=0.90 证明"代码/画布/优化没坏"，此时 orig in 偏低只说明
        # K=1 这一个臂的能力不足（正是需要 K=2/4/8 去对比的情形），不应砍掉后续扫描。
        if not l0_val_ok:
            print("[s1:L0] FAIL (val_opt 未达线) -> 拦住后续 K=2/4/8 扫描，请先排查画布/架构/超参", flush=True)
            return 42
        if not l0_in_ok:
            print(
                f"[s1:L0] WARNING: orig in={in_ok}/{in_tot} 低于 {args.l0_in_min}，"
                f"但 val_opt 已达线（代码与优化正常）=> 继续跑 K=2/4/8，仅记为 K=1 基线偏弱",
                flush=True,
            )
    return 0


def smoke_selftest() -> None:
    """零 GPU 极小合成数据端到端训练+评测+诊断冒烟测试。"""
    p0 = {
        "w": 5, "h": 4, "start": [0, 0], "goal": [3, 4],
        "obstacles": [[1, 1], [1, 2]], "gate": None,
    }
    p1 = {
        "w": 5, "h": 4, "start": [0, 0], "goal": [2, 4],
        "obstacles": [[0, 2], [2, 2]],
        "gate": {"switch": [1, 0], "gate_cell": [1, 2]},
    }
    from harpll.t1_path import recompute
    recs = []
    for idx, (p, tmpl) in enumerate([(p0, "T1-corridor-01"), (p1, "T1-gate-01")]):
        out = recompute(p)
        recs.append({
            "sample_id": f"smoke_{idx}",
            "family": "T1",
            "template_id": tmpl,
            "split_role": "train",
            "params": p,
            "answer": out["answer"],
            "struct_id": {"param_hash": f"h_{idx}"},
            "views": {"nl": "stub"},
        })
    recs_eval = []
    for r in recs:
        r2 = dict(r)
        r2["split_role"] = "ood_len3"
        recs_eval.append(r2)

    with tempfile.TemporaryDirectory(prefix="s1st_") as tmp:
        tr_fp = os.path.join(tmp, "train.jsonl")
        ev_fp = os.path.join(tmp, "eval.jsonl")
        with open(tr_fp, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        with open(ev_fp, "w", encoding="utf-8") as f:
            for r in recs_eval:
                f.write(json.dumps(r) + "\n")
        out_dir = os.path.join(tmp, "out")
        rc = train_and_eval(build_parser().parse_args([
            "--k-loops", "2",
            "--data", tr_fp,
            "--out", out_dir,
            "--epochs", "1",
            "--batch-size", "4",
            "--d-model", "64",
            "--d-ff", "128",
            "--n-heads", "2",
            "--eval-specs", f"orig={ev_fp}",
            "--device", "cpu",
        ]))
        assert rc == 0
        assert os.path.exists(os.path.join(out_dir, "s1rec_k2_orig_deep.json"))
    print("[train_stage1_rec] selftest PASS", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-loops", type=int, default=1)
    ap.add_argument("--data", default="data/mix_M50_d4_g2d")
    ap.add_argument("--out", default="out_s1_rec/k1")
    ap.add_argument("--eval-out", default="")
    ap.add_argument("--eval-specs", default="orig=data/e17_eval_orig,rot180=data/e17_eval_rot180,rotfliph=data/e17_eval_rotfliph")
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=0, help="0=不分块, >0=梯度累积微批")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--margin-gamma", type=float, default=2.0)
    ap.add_argument("--margin-lambda", type=float, default=0.5)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--gate-init", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-last", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--enforce-l0-gate", action="store_true")
    ap.add_argument("--l0-val-min", type=float, default=0.90)
    ap.add_argument("--l0-in-min", type=float, default=0.50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selftest", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.selftest:
        smoke_selftest()
        return
    rc = train_and_eval(args)
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
