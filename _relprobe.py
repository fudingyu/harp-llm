# 探针:M50 在 rel 格式下(未训练过)能走对多少?
# 目的:若模型零样本就能用"还剩 d 步",说明该格式易读,值得训练。
import json, sys, os
sys.path.insert(0,'.')
import torch
from harpll.t1_value import (load_model, load_tok, _a_ids, T1Env, state_text,
                             ACTIONS, model_action_probs, eval_actions)

def _rel_probs(model, tok, rec, env, s, path, device, aid):
    """用 rel 格式构造 prompt,取四动作概率。"""
    text = state_text(rec, path, rel=True) + "下一步: "
    ids = tok(text)["input_ids"]
    with torch.no_grad():
        h = model.model(input_ids=torch.tensor([ids], device=device)).last_hidden_state[0,-1]
        lg = model.lm_head(h).float()
    p = torch.softmax(lg[torch.tensor([aid[a] for a in ACTIONS])], -1)
    return {a: float(p[i]) for i,a in enumerate(ACTIONS)}

root='out_s3/_m50root'
tok=load_tok(); aid=_a_ids(tok)
m=load_model(root, 20261113, 'F0', 'cpu'); m.eval()
print('[rel] loaded', flush=True)

recs=[json.loads(l) for l in open('data/pilot_v8/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r['split_role']=='ood_len' and r['family']=='T1'][:10]

for use_rel in [False, True]:
    ok=0
    for r in pool:
        e=T1Env(r['params']); s=e.init_state(); path=[]
        for _ in range(90):
            if e.is_goal(s) and len(path)>=e.min_answer_steps(): break
            legal=e.legal(s)
            if not legal: break
            p=model_action_probs(m,tok,r,path,'cpu',aid) if not use_rel else \
              _rel_probs(m,tok,r,e,s,path,'cpu',aid)
            a=max(legal,key=lambda x:p[x])
            s=e.step(s,a); path.append((a,s))
        o,_=eval_actions(r,[a for a,_ in path])
        ok+=int(o)
    print('[rel] %s: %d/%d'%('rel' if use_rel else 'abs', ok, len(pool)), flush=True)
