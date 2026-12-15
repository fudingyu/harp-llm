"""在已知贪心成功的题上,用 passk_legal.sample_legal 直接测,定位 bug。"""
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

# 贪心成功的题(上一步实测)
for sid in ["T1-L3-00008", "T1-L3-00034", "T1-L3-00035", "T1-L3-00036"]:
    rec = pool[sid]
    env = T1Env(rec["params"])
    topt = env.bfs(env.init_state())
    torch.manual_seed(20261113 * 100003 + list(pool).index(sid))
    res = sample_legal(m, tok, aid, rec, env, topt, 8, dev)
    print(f"{sid} topt={topt}: sample_legal -> {res}")
    print(f"   成功 {sum(ok for ok, _ in res)}/8")
