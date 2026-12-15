import json, sys, collections
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import T1Env, DMAP, ACTIONS

def man(env,s): return abs(s[0]-env.goal[0])+abs(s[1]-env.goal[1])

# 统计每道深带题的 "conflict_multi 步数"(沿 gold 路径)
recs=[json.loads(l) for l in open('/root/harpll_cot_env/data/ood_len3/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r['split_role']=='ood_len3' and r['family']=='T1']
cm={}
for r in pool:
    e=T1Env(r['params']); s=e.init_state()
    acts=(r.get('answer') or {}).get('actions') or []
    n=0
    for a in acts:
        cur=man(e,s)
        md=[x for x in e.legal(s) if man(e,e.step(s,x))==cur-1]
        if len(md)>=2: n+=1
        s=e.step(s,a)
    cm[r['sample_id']]=n

for tag,p in [('M50','/root/harpll_cot_env/out_mix/M50_derail.json'),
              ('best','/root/harpll_cot_env/out_s3/best_derail.json')]:
    d=json.load(open(p,encoding='utf-8'))
    b=collections.defaultdict(lambda:[0,0])
    for row in d['per_problem']:
        c=cm.get(row['sid'],0)
        k=(c//5)*5
        b[k][0]+= 1 if row['success'] else 0
        b[k][1]+=1
    print('===',tag,'(按 gold 路径上 conflict_multi 步数分桶)')
    for k in sorted(b):
        ok,n=b[k]
        print('  cm %2d-%2d: %d/%d = %.2f'%(k,k+4,ok,n,ok/n))
