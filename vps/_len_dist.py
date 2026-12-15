# -*- coding: utf-8 -*-
import json, sys, collections
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import T1Env
for split,data in [('train','data/pilot_v8'),('ood_len','data/pilot_v8'),
                   ('ood_len2','data/ood_len2'),('ood_len3','data/ood_len3')]:
    recs=[json.loads(l) for l in open(data+'/samples.jsonl',encoding='utf-8')]
    pool=[r for r in recs if r.get('split_role')==split and r.get('family')=='T1']
    ds=[]
    for r in pool:
        e=T1Env(r['params']); d=e.bfs(e.init_state())
        if d is not None: ds.append(d)
    if not ds: continue
    ds.sort()
    b=collections.Counter()
    for d in ds:
        b[(d//10)*10]+=1
    print('%-9s n=%4d  min=%2d p25=%2d med=%2d p75=%2d max=%2d'%(
        split,len(ds),ds[0],ds[len(ds)//4],ds[len(ds)//2],ds[3*len(ds)//4],ds[-1]))
    print('          分布:',dict(sorted(b.items())))
