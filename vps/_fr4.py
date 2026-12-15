# -*- coding: utf-8 -*-
import json, sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import T1Env
from harpll.frontier import bfs_frontier, frontier_text

recs=[json.loads(l) for l in open('data/ood_len3/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r.get('split_role')=='ood_len3' and r.get('family')=='T1'][:8]
for r in pool:
    e=T1Env(r['params']); s0=e.init_state(); d=e.bfs(s0)
    fr=bfs_frontier(e)
    mx=max(x[0] for x in fr) if fr else -1
    # 起点真实状态距离
    dt=None
    for dd,cs in fr:
        if (s0[0],s0[1],s0[2]) in cs: dt=dd; break
    t=frontier_text(r,e,max_layers=8)
    key='(%d,%d)'%(s0[0],s0[1])
    print('topt=%s maxlayer=%d startdist=%s gate=%s in_table=%s'%(
        d,mx,dt,bool(e.gate),key in t))
