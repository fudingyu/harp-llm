# -*- coding: utf-8 -*-
import json, sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import load_tok, state_text, T1Env
tok=load_tok()
recs=[json.loads(l) for l in open('data/ood_len3/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r.get('split_role')=='ood_len3' and r.get('family')=='T1'][:50]
import collections
over=collections.Counter()
for r in pool:
    e=T1Env(r['params']); s0=e.init_state()
    d=e.bfs(s0)
    if d is None: continue
    # 模拟走到最后一步时的 prompt 长度
    p=[]
    s=s0
    acts=r.get('answer',{}).get('actions') or []
    for a in acts:
        p.append((a,s)); s=e.step(s,a)
    txt=state_text(r,p)+'第%d步: '%(len(p)+1)
    n=len(tok(txt))
    for c in (640,1024,1280,1536):
        if n>c: over[c]+=1
    over['max']=max(over.get('max',0),n)
print('深带末步 token: max=%d'%over['max'])
for c in (640,1024,1280,1536):
    print('  CTX=%d 超限 %d/50'%(c,over[c]))
