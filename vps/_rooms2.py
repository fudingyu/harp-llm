import json, sys, statistics, collections
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import T1Env

def man(e,s): return abs(s[0]-e.goal[0])+abs(s[1]-e.goal[1])
recs=[json.loads(l) for l in open('/root/harpll_cot_env/data/ood_len3/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r['split_role']=='ood_len3' and r['family']=='T1']
by=collections.defaultdict(list)
for r in pool:
    e=T1Env(r['params']); s=e.init_state()
    acts=(r.get('answer') or {}).get('actions') or []
    nlegal=[]; nfree1=0; nfree0=0
    for a in acts:
        lg=e.legal(s); nlegal.append(len(lg))
        if len(lg)==1: nfree1+=1
        md=[x for x in lg if man(e,e.step(s,x))==man(e,s)-1]
        if len(md)==0: nfree0+=1
        s=e.step(s,a)
    t=r['struct_id']['template_id'].replace('T1-','')
    by[t].append((statistics.mean(nlegal), nfree1, nfree0, len(acts)))
print('%-12s %4s %10s %10s %10s'%('template','n','avg_legal','free==1步','detour步'))
for t in sorted(by):
    v=by[t]
    print('%-12s %4d %10.2f %10.1f %10.1f'%(
        t,len(v),statistics.mean(x[0] for x in v),
        statistics.mean(x[1] for x in v), statistics.mean(x[2] for x in v)))
