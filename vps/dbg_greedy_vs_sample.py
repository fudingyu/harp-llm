"""最小对照:同一题,贪心 vs 采样,逐步打印决策,定位分歧点。"""
import json, os, sys
import torch
from harpll.t1_value import (load_model, load_tok, _a_ids, T1Env,
                             state_text, ACTIONS)
from harpll.train_t3_grpo import batch_logits, idx4_tensor

dev = "cuda"
m = load_model("out_k/best", 20261113, "F0", dev)
tok = load_tok()
aid = _a_ids(tok)
i4 = idx4_tensor(aid, dev)

recs = [json.loads(l) for l in
        open("data/ood_len3/samples.jsonl", encoding="utf-8")]
pool = [r for r in recs if r["split_role"] == "ood_len3"][:1]
rec = pool[0]
env = T1Env(rec["params"])
topt = env.bfs(env.init_state())
print("sid", rec["sample_id"], "topt", topt)

# --- 贪心 ---
s = env.init_state()
path = []
for t in range(topt):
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
    top = max(legal, key=lambda a: pv[a])
    top_all = ACTIONS[int(torch.argmax(lg))]
    keep = [a for a in legal
            if (lambda d2: d2 is not None and d2 == env.bfs(s) - 1)
            (env.bfs(env.step(s, a)))]
    print(f"  greedy step{len(path)+1}: legal={legal} top_legal={top} "
          f"top_all={top_all} p={pv[top]:.3f} keep={keep} ok={top in keep}")
    s = env.step(s, top)
    path.append((top, s))
print("greedy success:", env.is_goal(s) and len(path) == topt)

# --- 采样一条 ---
torch.manual_seed(12345)
s = env.init_state()
path2 = []
for t in range(topt + 8):
    if env.is_goal(s):
        break
    legal = env.legal(s)
    if not legal:
        break
    txt = state_text(rec, path2) + f"第{len(path2)+1}步: "
    with torch.no_grad():
        lg = batch_logits(m, tok, [txt], dev)[0, i4]
    mask = torch.tensor([0.0 if a in legal else -1e9 for a in ACTIONS], device=dev)
    p = torch.softmax(lg + mask, -1)
    ai = int(torch.multinomial(p, 1))
    a = ACTIONS[ai]
    if len(path2) < 8:
        print(f"  sample step{len(path2)+1}: legal={legal} chose={a} p={float(p[ai]):.3f}")
    s = env.step(s, a)
    path2.append((a, s))
print("sample success:", env.is_goal(s) and len(path2) == topt,
      "len", len(path2))
