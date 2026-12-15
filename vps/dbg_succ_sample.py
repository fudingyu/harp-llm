"""关键验证:贪心成功的题,采样 k 次是否也能成功?
若贪心成功但采样全败 => 采样口径有系统性问题,pass@k 不可信。
"""
import json
import torch
from harpll.t1_value import (load_model, load_tok, _a_ids, T1Env,
                             state_text, ACTIONS)
from harpll.train_t3_grpo import batch_logits, idx4_tensor
from harpll.geo import keep_actions

dev = "cuda"
m = load_model("out_k/best", 20261113, "F0", dev)
tok = load_tok()
aid = _a_ids(tok)
i4 = idx4_tensor(aid, dev)

recs = [json.loads(l) for l in
        open("data/ood_len3/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len3"]


def greedy(rec, env, topt):
    s = env.init_state()
    path = []
    for _ in range(topt + 8):
        if env.is_goal(s):
            break
        legal = env.legal(s)
        if not legal:
            break
        txt = state_text(rec, path) + f"第{len(path)+1}步: "
        with torch.no_grad():
            lg = batch_logits(m, tok, [txt], dev)[0, i4]
        p = torch.softmax(lg, -1)
        pv = {a: float(p[k]) for k, a in enumerate(ACTIONS)}
        a = max(legal, key=lambda x: pv[x])
        s = env.step(s, a)
        path.append((a, s))
    return int(env.is_goal(s) and len(path) == topt), path


def sample_k(rec, env, topt, k, seed):
    torch.manual_seed(seed)
    outs = []
    for _ in range(k):
        s = env.init_state()
        path = []
        for _ in range(topt + 8):
            if env.is_goal(s):
                break
            legal = env.legal(s)
            if not legal:
                break
            txt = state_text(rec, path) + f"第{len(path)+1}步: "
            with torch.no_grad():
                lg = batch_logits(m, tok, [txt], dev)[0, i4]
            mask = torch.tensor([0.0 if a in legal else -1e9
                                 for a in ACTIONS], device=dev)
            p = torch.softmax(lg + mask, -1)
            a = ACTIONS[int(torch.multinomial(p, 1))]
            s = env.step(s, a)
            path.append((a, s))
        outs.append(int(env.is_goal(s) and len(path) == topt))
    return outs


gsucc = []
for i, rec in enumerate(pool):
    env = T1Env(rec["params"])
    topt = env.bfs(env.init_state())
    ok, path = greedy(rec, env, topt)
    if ok:
        gsucc.append((i, rec, env, topt))
print(f"贪心成功 {len(gsucc)}/{len(pool)}")

print("\n对每个贪心成功的题,采样 k=8:")
tot = 0
for i, rec, env, topt in gsucc[:6]:
    outs = sample_k(rec, env, topt, 8, 1000 + i)
    print(f"  {rec['sample_id']} topt={topt}: 采样成功 {sum(outs)}/8")
    tot += sum(outs)
print(f"\n前 6 题采样合计 {tot}/48")
