"""精确对照:sample_legal(batch=32) vs 逐条采样,同一题,看是否 batch 导致差异。"""
import json
import torch
from harpll.t1_value import load_model, load_tok, _a_ids, T1Env, state_text, ACTIONS
from harpll.train_t3_grpo import batch_logits, idx4_tensor
from harpll.passk_legal import sample_legal

dev = "cuda"
m = load_model("out_k/best", 20261113, "F0", dev)
tok = load_tok()
aid = _a_ids(tok)
i4 = idx4_tensor(aid, dev)

recs = [json.loads(l) for l in open("data/ood_len3/samples.jsonl", encoding="utf-8")]
pool = {r["sample_id"]: r for r in recs if r["split_role"] == "ood_len3"}

# T1-L3-00008 已知贪心成功、采样 7/8
sid = "T1-L3-00008"
rec = pool[sid]
env = T1Env(rec["params"])
topt = env.bfs(env.init_state())
print(f"{sid} topt={topt}")

# A: sample_legal (batch)
torch.manual_seed(999)
resA = sample_legal(m, tok, aid, rec, env, topt, 8, dev)
print("A sample_legal(batch=8):", resA)

# B: 逐条循环(每次 k=1)
resB = []
for j in range(8):
    torch.manual_seed(1000 + j)
    resB += sample_legal(m, tok, aid, rec, env, topt, 1, dev)
print("B 逐条(k=1 x8):", resB)

# C: 打印第一条轨迹的每步选择
torch.manual_seed(999)
s = env.init_state()
path = []
for t in range(topt + 8):
    if env.is_goal(s):
        break
    legal = env.legal(s)
    if not legal:
        break
    txt = state_text(rec, path) + f"第{len(path)+1}步: "
    lg = batch_logits(m, tok, [txt], dev)[0, i4]
    mask = torch.tensor([0.0 if a in legal else -1e9 for a in ACTIONS], device=dev)
    p = torch.softmax(lg + mask, -1)
    a = ACTIONS[int(torch.multinomial(p, 1))]
    if t < 6:
        print(f"  C step{t+1}: legal={legal} chose={a} p={float(p[ACTIONS.index(a)]):.3f}")
    s = env.step(s, a)
    path.append((a, s))
print("C 单条结果:", env.is_goal(s), len(path))
