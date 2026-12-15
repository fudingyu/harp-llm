# -*- coding: utf-8 -*-
import json
recs=[json.loads(l) for l in open('data/pilot_v8/samples.jsonl',encoding='utf-8')]
for split in ['train','ood_len']:
    p=[r for r in recs if r.get('split_role')==split and r.get('family')=='T1']
    if not p: continue
    hs=sorted(r['params'].get('h',0) for r in p)
    ws=sorted(r['params'].get('w',0) for r in p)
    print('%-8s n=%d h[%d..%d] med=%d  w[%d..%d] med=%d'%(
        split,len(p),hs[0],hs[-1],hs[len(hs)//2],ws[0],ws[-1],ws[len(ws)//2]))
for split,data in [('ood_len2','data/ood_len2'),('ood_len3','data/ood_len3')]:
    r2=[json.loads(l) for l in open(data+'/samples.jsonl',encoding='utf-8')]
    p=[r for r in r2 if r.get('split_role')==split and r.get('family')=='T1']
    hs=sorted(r['params'].get('h',0) for r in p); ws=sorted(r['params'].get('w',0) for r in p)
    print('%-8s n=%d h[%d..%d] med=%d  w[%d..%d] med=%d'%(
        split,len(p),hs[0],hs[-1],hs[len(hs)//2],ws[0],ws[-1],ws[len(ws)//2]))
