import json, sys, statistics
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import T1Env

def man(e,s): return abs(s[0]-e.goal[0])+abs(s[1]-e.goal[1])
recs=[json.loads(l) for l in open('/root/harpll_cot_env/data/ood_len3/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r['split_role']=='ood_len3' and r['family']=='T1']
by={}
for r in pool:
    e=T1Env(r['params']); s=e.init_state()
    acts=(r.get('answer') or {}).get('actions') or []
    cm=0; det=0
    for a in acts:
        cur=man(e,s)
        md=[x for x in e.legal(s) if man(e,e.step(s,x))==cur-1]
        if len(md)>=2: cm+=1
        if len(md)==0: det+=1
        s=e.step(s,a)
    t=r['struct_id']['template_id'].replace('T1-','')
    by.setdefault(t,[]).append((cm,det,len(acts)))
print('%-10s %4s %14s %14s %8s'%('template','n','cm(med,mean)','det(med,mean)','topt'))
for t in sorted(by):
    v=by[t]; cm=[x[0] for x in v]; det=[x[1] for x in v]; L=[x[2] for x in v]
    print('%-10s %4d %6.0f %6.1f %6.0f %6.1f %8.0f'%(
        t,len(v),statistics.median(cm),statistics.mean(cm),
        statistics.median(det),statistics.mean(det),statistics.median(L)))
