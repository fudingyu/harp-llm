# -*- coding: utf-8 -*-
import json, sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import T1Env
from harpll.frontier import bfs_frontier

for split,data in [('train','data/s3_v8'),('ood_len3','data/ood_len3')]:
    recs=[json.loads(l) for l in open(data+'/samples.jsonl',encoding='utf-8')]
    pool=[r for r in recs if r.get('split_role')==split and r.get('family')=='T1'][:50]
    topt=[]; cov=[]
    for r in pool:
        e=T1Env(r['params']); s0=e.init_state()
        d=e.bfs(s0)
        if d is None: continue
        topt.append(d)
        cov.append(1 if d<=8 else 0)
    topt.sort()
    print('%-10s n=%d topt min=%d med=%d max=%d ; 起点落在前8层的比例=%.2f'%(
        split,len(topt),topt[0],topt[len(topt)//2],topt[-1],sum(cov)/len(cov)))
