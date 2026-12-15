# -*- coding: utf-8 -*-
"""实验 10a 自由运行:不用 gold 路线,让模型自己走,算三带成功率。

补齐预注册里唯一允许出"成功率"主张的读数(S7)。
输出:out_calib/s12_e10a_<tag>_<band>.json,格式 {"tag","band","free":[[sid,steps,ok],...]}

用法(VPS):
  python _e10_free_run.py --data data/probe/true --tag true --device cuda
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/harpll_cot_env")
from harpll.t1_value import load_model, load_tok, _a_ids, model_action_probs, T1Env

BAND = {"ood_len": "in", "ood_len2": "mid", "ood_len3": "deep"}
MAX_STEPS = 120

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--root", default="out_e10/R")
ap.add_argument("--seed", type=int, default=20261113)
ap.add_argument("--cond", default="F0")
ap.add_argument("--device", default="cuda")
ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题,用于冒烟")
args = ap.parse_args()

tok = load_tok(); aid = _a_ids(tok)
m = load_model(args.root, args.seed, args.cond, args.device); m.eval()

recs = [json.loads(l) for l in open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
os.makedirs("out_calib", exist_ok=True)

for band in ("in", "mid", "deep"):
    pool = [r for r in recs if r.get("family") == "T1" and BAND.get(r.get("split_role")) == band]
    if args.limit:
        pool = pool[:args.limit]
    out = []
    for r in pool:
        env = T1Env(r["params"]); s = env.init_state(); path = []
        for _ in range(MAX_STEPS):
            if env.is_goal(s):
                break
            p = model_action_probs(m, tok, r, path, args.device, aid)
            legal = env.legal(s)
            a = max(legal, key=lambda x: p[x])
            s = env.step(s, a); path.append((a, s))
        # 任务口径:不只是"走到终点",还要求步数恰为最短(与 _s12_discriminator.py 一致)
        ok = 1 if (env.is_goal(s) and len(path) == len(r["answer"]["actions"])) else 0
        out.append([r["sample_id"], len(path), ok])
    fp = f"out_calib/s12_e10a_{args.tag}_{band}.json"
    json.dump({"tag": args.tag, "band": band, "free": out}, open(fp, "w"), ensure_ascii=False)
    k = sum(x[2] for x in out)
    print(f"[free:{args.tag}:{band}] {k}/{len(out)} = {k/max(len(out),1):.3f} -> {fp}")

print(f"[free:{args.tag}] ALLDONE")
