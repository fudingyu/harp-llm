# -*- coding: utf-8 -*-
"""放宽口径:允许 topt+δ 步内到达,看 success 上升多少。

动机(docs/SECOND-OPINION-ASSESSMENT §16.4):
  p_keep 是双稳态:冲突步上做对时 0.97、做错时 0.005,中间几乎为空。
  ⇒ 失败是"离散事件",不是"精度不足"。
  ⇒ 那么"崩了之后能不能恢复"可能是最大杠杆,而我们从未测过。

  现在口径极严:任一步偏离最短路即判负。但模型崩后继续走,且走得不错。
  本脚本测:若允许 δ 步额外预算(即 success = 到达 goal 且 steps <= topt+δ),
  success 会升到多少。

**注意**:这是"改判卷方式",不是模型能力。必须与无门控单条能力分线报告。
"""
from __future__ import annotations
import argparse, json, os
import torch
from .t1_value import load_model, load_tok, _a_ids, T1Env, state_text, ACTIONS
from .train_t3_grpo import batch_logits, idx4_tensor


def eval_slack(model, tok, aid, pool, device, deltas=(0, 1, 2, 3, 5, 8)):
    envs = [T1Env(r["params"]) for r in pool]
    states = [e.init_state() for e in envs]
    paths = [[] for _ in pool]
    topts = [e.bfs(s) for e, s in zip(envs, states)]
    i4 = idx4_tensor(aid, device)
    active = [i for i in range(len(pool)) if topts[i] is not None]
    maxT = max((topts[i] or 0) + max(deltas) + 1 for i in active) if active else 0
    # 记录每题首次到达 goal 的步数
    reach = {}
    for _t in range(maxT):
        batch = []
        for i in active:
            e, s, L = envs[i], states[i], len(paths[i])
            if i in reach or not e.legal(s):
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
            s2 = e.step(s, top)
            states[i] = s2
            paths[i].append((top, s2))
            if e.is_goal(s2):
                reach[i] = len(paths[i])
    out = []
    for d in deltas:
        n_ok = sum(1 for i in range(len(pool))
                   if i in reach and reach[i] <= (topts[i] or 0) + d)
        out.append({"delta": d, "n_ok": n_ok,
                    "success": round(n_ok / len(pool), 4)})
    return out, reach, topts


SPECS = [("ood_len", "data/pilot_v8"), ("ood_len2", "data/ood_len2"),
         ("ood_len3", "data/ood_len3")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    m = load_model(args.root, args.seed, "F0", args.device)
    tok = load_tok(); aid = _a_ids(tok)
    res = {"root": args.root, "note": "放宽口径:允许 topt+delta 步;非模型能力读数",
           "rows": []}
    for split, data in SPECS:
        recs = [json.loads(l) for l in
                open(os.path.join(data, "samples.jsonl"), encoding="utf-8")]
        pool = [r for r in recs if r["split_role"] == split and r["family"] == "T1"]
        if not pool:
            continue
        rows, reach, topts = eval_slack(m, tok, aid, pool, args.device)
        print(f"[slack] {split}: " + " ".join(
            f"d={x['delta']}:{x['success']:.2f}" for x in rows), flush=True)
        res["rows"].append({"split": split, "table": rows,
                            "n_reached": len(reach), "n": len(pool)})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[slack] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
