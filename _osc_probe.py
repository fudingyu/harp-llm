# -*- coding: utf-8 -*-
"""验证:模型的自由生成轨迹里,是否也存在"2-步振荡"?

已确立的两件事:
  A. 零模型曼哈顿贪心:允许回访时 47/50(深带)轨迹陷入周期 2 的死循环;
     禁回访后成功从 3/50 → 7/50。⇒ 增益来自"防振荡"。
  B. 模型在冲突步上 p_keep < 0.02(§10.3):给正确动作几乎零概率。

若模型轨迹也大量出现 2-步振荡,则:
  ⇒ 深带失败的主导机制是"同距候选间无判别信号 ⇒ 振荡",
    而不是"距离算不准"。
  ⇒ 药方是**在推理侧打断振荡**(禁回访/振荡惩罚),而非加数据或加深度。

做法:跑自由生成,记录状态序列,统计
  - 出现 2-步振荡(A→B→A)的题数
  - 振荡发生的步号分布(前段 vs 后段)
  - 振荡题 vs 非振荡题的成功率
"""
import argparse, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(4)
from harpll.t1_value import (load_model, load_tok, _a_ids, model_action_probs,
                             eval_actions, T1Env)

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--data", default="data/ood_len3")
ap.add_argument("--split", default="ood_len3")
ap.add_argument("--max-steps", type=int, default=110)
args = ap.parse_args()

tok = load_tok()
aid = _a_ids(tok)
m = load_model(args.root, 20261113, "F0", "cpu")
m.eval()
print(f"[osc:{args.tag}] loaded {args.root}", flush=True)

recs = [json.loads(l) for l in open(args.data + "/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == args.split and r["family"] == "T1"]

n_osc = 0
n_ok = 0
osc_pos = collections.Counter()
per = []
for i, r in enumerate(pool):
    env = T1Env(r["params"])
    s = env.init_state()
    path, states = [], [s]
    for _ in range(args.max_steps):
        if env.is_goal(s) and len(path) >= env.min_answer_steps():
            break
        legal = env.legal(s)
        if not legal:
            break
        p = model_action_probs(m, tok, r, path, "cpu", aid)
        a = max(legal, key=lambda x: p[x])
        s = env.step(s, a)
        path.append((a, s))
        states.append(s)
    acts = [a for a, _ in path]
    ok, _ = eval_actions(r, acts)
    # 找 2-步振荡:states[t] == states[t-2]
    oscs = [t for t in range(2, len(states)) if states[t] == states[t - 2]]
    n_osc += bool(oscs)
    n_ok += int(ok)
    for t in oscs:
        osc_pos["early" if t < 20 else "late"] += 1
    per.append([r["sample_id"], r["template_id"], int(ok), len(oscs),
                len(states) - 1, r["answer"]["optimal_len"]])
    if (i + 1) % 5 == 0:
        print(f"[osc:{args.tag}] {i+1}/{len(pool)} ok={n_ok} osc={n_osc}",
              flush=True)

print(f"\n[osc:{args.tag}] {n_ok}/{len(pool)} = {n_ok/len(pool):.3f}", flush=True)
print(f"[osc:{args.tag}] 含 2-步振荡的题: {n_osc}/{len(pool)} = "
      f"{n_osc/len(pool):.3f}", flush=True)
print(f"[osc:{args.tag}] 振荡位置: {dict(osc_pos)}", flush=True)

osc_ok = sum(1 for x in per if x[3] > 0 and x[2])
osc_n = sum(1 for x in per if x[3] > 0)
non_ok = sum(1 for x in per if x[3] == 0 and x[2])
non_n = sum(1 for x in per if x[3] == 0)
print(f"[osc:{args.tag}] 有振荡题成功率: {osc_ok}/{osc_n} = "
      f"{osc_ok/max(osc_n,1):.3f}", flush=True)
print(f"[osc:{args.tag}] 无振荡题成功率: {non_ok}/{non_n} = "
      f"{non_ok/max(non_n,1):.3f}", flush=True)

json.dump(per, open(f"out_calib/osc_{args.tag}.json", "w"),
          ensure_ascii=False, indent=1)
print("[osc] DONE", flush=True)
