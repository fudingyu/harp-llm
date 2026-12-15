# -*- coding: utf-8 -*-
import json, sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import T1Env
from harpll.frontier import frontier_text, state_text_frontier
from harpll.o1_cot import STEPS_MARK

for split,data in [('train','data/pilot_v8'),('ood_len3','data/ood_len3')]:
    recs=[json.loads(l) for l in open(data+'/samples.jsonl',encoding='utf-8')]
    pool=[r for r in recs if r.get('split_role')==split and r.get('family')=='T1'][:50]
    cov=0; n=0; lens=[]
    for r in pool:
        e=T1Env(r['params']); s0=e.init_state()
        d=e.bfs(s0)
        if d is None: continue
        n+=1
        t=frontier_text(r, e, max_layers=8)
        lens.append(len(t))
        # 起点格是否出现在表里
        key='(%d,%d)'%(s0[0],s0[1])
        if key in t: cov+=1
    lens.sort()
    print('%-10s n=%d 起点在表中=%d/%d (%.2f) chars med=%d max=%d'%(
        split,n,cov,n,cov/n,lens[len(lens)//2],lens[-1]))

# 训练/推理一致性
bad=0
for r in pool[:20]:
    e=T1Env(r['params'])
    a=(r['views']['nl']+frontier_text(r,e,max_layers=8)
       +"\n行走:\n"+STEPS_MARK)
    b=state_text_frontier(r,[],e,max_layers=8)
    if a!=b: bad+=1
print('训练/推理一致: %d/20'%(20-bad))
