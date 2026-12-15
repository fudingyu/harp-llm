# -*- coding: utf-8 -*-
import json, sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import load_tok, state_text, T1Env
from harpll.frontier import frontier_text, FRONTIER_END
tok=load_tok()
recs=[json.loads(l) for l in open('data/ood_len3/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r.get('split_role')=='ood_len3' and r.get('family')=='T1'][:50]
mx=0; over={c:0 for c in (640,1024,1280)}
for r in pool:
    e=T1Env(r['params']); s0=e.init_state()
    if e.bfs(s0) is None: continue
    p=[]; s=s0
    for a in (r.get('answer',{}).get('actions') or []):
        p.append((a,s)); s=e.step(s,a)
    fr=frontier_text(r,e,max_layers=8)
    txt=r['views']['nl']+fr+FRONTIER_END+state_text(r,p)[len(r['views']['nl']):]+'第%d步: '%(len(p)+1)
    n=len(tok(txt)); mx=max(mx,n)
    for c in over:
        if n>c: over[c]+=1
print('深带带前沿表 末步 token max=%d'%mx)
for c in sorted(over): print('  CTX=%d 超限 %d/50'%(c,over[c]))
