# -*- coding: utf-8 -*-
"""实验 11 评测:q_f(K) 曲线 + 自由运行三带(同权重,只改推理轮数 K)。

口径(预注册 §5 冻结):
  forced 步 = gold 路线上 BFS 唯一最优步 (`len(keep) == 1`, 与 qf_band 实现及 E10 同口径)。
  q_f       = 这些状态上模型在**合法动作**里 argmax 是否等于 gold 动作。
  解题      = 走到终点 **且** 步数恰为最短(`len(path)==len(answer.actions)`)。
分母:主总体 = 数据里该带 family=T1 的全部题(带内 `ood_len` / 中带 `ood_len2` /
      深带 `ood_len3`),默认取前 50 题(与既有读数同口径)。

用法(VPS):
  python _e11_loop_eval.py --root out_e11/A --tag A --ks 1,2,3,4 --modes qf,free
  python _e11_loop_eval.py --root out_e11/C --tag C --ks 1 --modes qf,free
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")
import torch

from harpll.t1_value import (T1Env, _a_ids, load_tok, model_action_probs)
from harpll.loopdepth import install_loop, load_loop_state

BANDS = (("in", "data/pilot_v8", "ood_len"),
         ("mid", "data/ood_len2", "ood_len2"),
         ("deep", "data/ood_len3", "ood_len3"))
MAX_STEPS = 120


def build_model(root, seed, cond, lo, hi, device, loop_on=True):
    from transformers import AutoModelForCausalLM
    from harpll.o1_gate2 import HF_DIR, inject_lora, lora_alpha, lora_rank
    m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
    inject_lora(m, r=lora_rank(), alpha=lora_alpha())
    if loop_on:
        ctl = install_loop(m, lo, hi, rounds=1)
    else:
        ctl = None
    ckpt = os.path.join(root, f"seed{seed}", cond, f"{cond}_lora.pt")
    sd = torch.load(ckpt, map_location="cpu")
    load_loop_state(m, sd)
    m.eval()
    return m.to(device), ctl


def gold_states(rec):
    """返回 [(a, s_post), ...] 黄金路径(与 state_text 走后状态口径一致)。"""
    env = T1Env(rec["params"])
    s = env.init_state()
    path = []
    for a in rec["answer"]["actions"]:
        s = env.step(s, a)
        path.append((a, s))
    return env, path


def qf_band(m, tok, aid, recs, device, ctl, K, tag, view="nl"):
    """返回 [sid, template, j, n_keep, correct, gold, chosen] 逐状态。

    forced 口径与 harpll/derail_probe.py 一致:该状态下只有 1 个"保距动作"
    (`bfs(step(s,a)) == bfs(s)-1` 的动作恰有 1 个)。注意不是曼哈顿单调。
    """
    if ctl is not None:
        ctl.set_rounds(K)
    rows, nf, nc = [], 0, 0
    for r in recs:
        env, path = gold_states(r)
        s = env.init_state()
        for j, (ga, s_post) in enumerate(path):
            dcur = env.bfs(s)
            legal = env.legal(s)
            keep = [x for x in legal
                    if dcur is not None and env.bfs(env.step(s, x)) == dcur - 1]
            if len(keep) == 1:
                p = model_action_probs(m, tok, r, path[:j], device, aid, view=view)
                ch = max(legal, key=lambda x: p[x])
                ok = int(ch == keep[0])
                rows.append([r["sample_id"], r["template_id"], j, len(keep), ok,
                             keep[0], ch])
                nf += 1
                nc += ok
            s = s_post
    print(f"[qf:{tag}:K{K}] {nc}/{nf} = {nc/max(nf,1):.4f}", flush=True)
    return rows, nc, nf


def free_band(m, tok, aid, recs, device, ctl, K, tag, view="nl"):
    if ctl is not None:
        ctl.set_rounds(K)
    out = []
    for r in recs:
        env = T1Env(r["params"])
        s = env.init_state()
        path = []
        for _ in range(MAX_STEPS):
            if env.is_goal(s):
                break
            p = model_action_probs(m, tok, r, path, device, aid, view=view)
            legal = env.legal(s)
            a = max(legal, key=lambda x: p[x])
            s = env.step(s, a)
            path.append((a, s))
        ok = 1 if (env.is_goal(s) and len(path) == len(r["answer"]["actions"])) else 0
        out.append([r["sample_id"], len(path), ok])
    k = sum(x[2] for x in out)
    print(f"[free:{tag}:K{K}] {k}/{len(out)} = {k/max(len(out),1):.3f}",
          flush=True)
    return out, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--cond", default="F0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lo", type=int, default=8)
    ap.add_argument("--hi", type=int, default=20)
    ap.add_argument("--no-loop", action="store_true",
                    help="该 ckpt 未装循环(C/B 臂)")
    ap.add_argument("--ks", default="1,2,3,4")
    ap.add_argument("--modes", default="qf,free")
    ap.add_argument("--bands", default="in,mid,deep")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out-dir", default="out_calib")
    ap.add_argument("--view", default="nl",
                    help="题面视角(E11-v2/E17 基座须传 nl_grid2d)")
    ap.add_argument("--data-dir", default="",
                    help="三带合并数据目录(如 data/e17_eval_orig);空=用 BANDS 内置")
    args = ap.parse_args()

    want = set(args.modes.split(","))
    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    bands = [b for b in BANDS if b[0] in set(args.bands.split(","))]

    tok = load_tok()
    aid = _a_ids(tok)
    m, ctl = build_model(args.root, args.seed, args.cond, args.lo, args.hi,
                         args.device, loop_on=not args.no_loop)
    print(f"[e11:{args.tag}] loaded {args.root} loop={not args.no_loop}",
          flush=True)

    pools = {}
    for name, ddir, split in bands:
        ddir = args.data_dir or ddir
        recs = [json.loads(l) for l in
                open(os.path.join(ddir, "samples.jsonl"), encoding="utf-8")]
        pools[name] = [r for r in recs
                       if r["split_role"] == split and r.get("family") == "T1"
                       ][:args.limit]
        print(f"[e11:{args.tag}] {name}: n={len(pools[name])}", flush=True)

    if args.view and args.view != "nl":
        for name in pools:
            if pools[name] and args.view not in pools[name][0].get("views", {}):
                raise RuntimeError(
                    f"--view {args.view} 不在 {name} 样本的 views 里(会静默回退 nl)")
        print(f"[e11:{args.tag}] view={args.view} OK", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    summary = {}
    for K in ks:
        for name, _, _ in bands:
            if "qf" in want:
                rows, nc, nf = qf_band(m, tok, aid, pools[name], args.device,
                                       ctl, K, f"{args.tag}:{name}",
                                       view=args.view)
                json.dump({"tag": args.tag, "band": name, "K": K,
                           "n_forced": nf, "n_correct": nc, "rows": rows},
                          open(os.path.join(
                              args.out_dir, f"e11_{args.tag}_qf_{name}_K{K}.json"),
                              "w"), ensure_ascii=False)
                summary.setdefault(name, {}).setdefault("qf", {})[K] = [nc, nf]
            if "free" in want:
                out, k = free_band(m, tok, aid, pools[name], args.device,
                                   ctl, K, f"{args.tag}:{name}",
                                   view=args.view)
                json.dump({"tag": args.tag, "band": name, "K": K, "free": out},
                          open(os.path.join(
                              args.out_dir, f"e11_{args.tag}_free_{name}_K{K}.json"),
                              "w"), ensure_ascii=False)
                summary.setdefault(name, {}).setdefault("free", {})[K] = [k, len(out)]
        print(f"[e11:{args.tag}] K={K} 完成 ({time.time()-t0:.0f}s)", flush=True)

    if ctl is not None:
        summary["gate"] = ctl.gate_stats()
    json.dump(summary, open(os.path.join(args.out_dir,
                                         f"e11_{args.tag}_summary.json"), "w"),
              ensure_ascii=False, indent=1)
    print(f"[e11:{args.tag}] DONE ({time.time()-t0:.0f}s) -> {args.out_dir}",
          flush=True)


if __name__ == "__main__":
    main()
