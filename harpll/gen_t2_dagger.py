# -*- coding: utf-8 -*-
"""T2 数据:DAgger 式步级标签(train T1,只用 BFS 距离做教师)。

学生按自己的 top-1 走;教师在该状态给出"保距动作集"A*(BFS 距离严格减 1)。
若学生动作不在 A*,记录该首错步,并用教师动作(max p within A*)继续,
使轨迹回到最短路径;轨迹上的每个状态都记录 (path, A*, student, is_opt)。

产物 JSONL: 每行 {sample_id, gate, topt, success, examples:[...]}
用法(VPS):
  python -m harpll.gen_t2_dagger --seed 20261113 --limit 600 \
      --out out_t2/dagger_s13.jsonl
"""
from __future__ import annotations

import argparse
import json
import os

from .t1_value import T1Env, load_model, load_tok, _a_ids, model_action_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pilot_v8")
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    recs = [json.loads(l) for l in
            open(os.path.join(args.data, "samples.jsonl"), encoding="utf-8")]
    pool = [r for r in recs
            if r["split_role"] == "train" and r["family"] == "T1"]
    pool = pool[::args.stride]
    if args.limit:
        pool = pool[:args.limit]
    print(f"[t2gen] seed={args.seed} problems={len(pool)}", flush=True)

    m = load_model("out_v8", args.seed, "F0", "cuda")
    tok = load_tok()
    aid = _a_ids(tok)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fout = open(args.out, "w", encoding="utf-8")
    n_ex = n_ok = 0
    for i, r in enumerate(pool):
        env = T1Env(r["params"])
        s = env.init_state()
        topt = env.bfs(s)
        path, ex = [], []
        for _ in range((topt or 0) + 8):
            if topt is None:
                break
            if env.is_goal(s) and len(path) >= topt:
                break
            legal = env.legal(s)
            if not legal:
                break
            dcur = env.bfs(s)
            if dcur is None:
                break
            A = [a for a in legal if env.bfs(env.step(s, a)) == dcur - 1]
            p = model_action_probs(m, tok, r, path, "cuda", aid)
            a_s = max(legal, key=lambda x: p[x])
            if A:
                ex.append({
                    "path_actions": [x for x, _ in path],
                    "path_states": [[st[0], st[1], int(st[2])]
                                    for _, st in path],
                    "opt": A,
                    "student": a_s,
                    "is_opt": int(a_s in A),
                    "step": len(path) + 1,
                    "topt": topt,
                })
            a = a_s if a_s in A else (max(A, key=lambda x: p[x]) if A else a_s)
            s = env.step(s, a)
            path.append((a, s))
        ok = int(topt is not None and env.is_goal(s) and len(path) == topt)
        n_ok += ok
        n_ex += len(ex)
        fout.write(json.dumps({
            "sample_id": r["sample_id"], "gate": bool(r["params"].get("gate")),
            "topt": topt, "success": ok, "examples": ex,
        }, ensure_ascii=False) + "\n")
        if (i + 1) % 50 == 0:
            print(f"[t2gen] {i+1}/{len(pool)} ex={n_ex} success={n_ok}",
                  flush=True)
    fout.close()
    print(f"[t2gen] done problems={len(pool)} examples={n_ex} "
          f"success={n_ok}", flush=True)


if __name__ == "__main__":
    main()
