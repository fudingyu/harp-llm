# -*- coding: utf-8 -*-
import json, sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import load_tok, state_text, T1Env
from harpll.frontier import frontier_text, FRONTIER_END
from harpll.o1_cot import cot_lines
tok=load_tok()
recs=[json.loads(l) for l in open('data/ood_len3/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r.get('split_role')=='ood_len3' and r.get('family')=='T1'][:50]
r0=pool[0]
print('keys:',list(r0.keys()))
print('answer:',str(r0.get('answer'))[:200])
print('has cot:', 'cot' in r0)
mx=0; over={c:0 for c in (640,1024,1280)}
for r in pool:
    e=T1Env(r['params']); s0=e.init_state()
    if e.bfs(s0) is None: continue
    # 用 gold 动作序列(若在 answer.actions / cot)
    acts=(r.get('answer') or {}).get('actions') or []
    if not acts: continue
    p=[]; s=s0
    for a in acts:
        p.append((a,s)); s=e.step(s,a)
    lines=cot_lines(r)
    head=r['views']['nl']+frontier_text(r,e,max_layers=8)+FRONTIER_END
    body=head+"\n步骤：\n"+"\n".join(lines)+"\n"
    n=len(tok(body)); mx=max(mx,n)
    for c in over:
        if n>c: over[c]+=1
print('末步(含完整答案) token max=%d'%mx)
for c in sorted(over): print('  CTX=%d 超限 %d/50'%(c,over[c]))
