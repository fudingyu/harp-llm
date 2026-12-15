# -*- coding: utf-8 -*-
import json, sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import T1Env
from harpll.frontier import bfs_frontier

recs=[json.loads(l) for l in open('data/ood_len3/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r.get('split_role')=='ood_len3' and r.get('family')=='T1'][:3]
for r in pool:
    e=T1Env(r['params']); s0=e.init_state(); d=e.bfs(s0)
    fr=bfs_frontier(e)
    # 找起点格出现的所有层
    hits=[dd for dd,cs in fr if any((c[0],c[1])==(s0[0],s0[1]) for c in cs)]
    exact=[dd for dd,cs in fr if (s0[0],s0[1],s0[2]) in cs]
    print('topt=%d 起点格出现在层%s ; 精确状态在层%s'%(d,sorted(hits),exact))
