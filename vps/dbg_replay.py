import json
from harpll.t1_value import T1Env
from harpll.t1_path import verify
recs={}
for l in open('data/pilot_v5/samples.jsonl'):
    r=json.loads(l); recs[r['sample_id']]=r
R=json.load(open('out_t1_rollout2_20261113/filter_actions.json',encoding='utf-8'))
n=0
for sid in R:
    if sid.startswith('__'): continue
    r=recs[sid]
    if r['split_role']!='ood_len' or r['family']!='T1': continue
    v=verify(r['params'],R[sid]); ok=bool(v['ok'] and v.get('optimal'))
    env=T1Env(r['params']); s=env.init_state()
    for i,a in enumerate(R[sid]):
        dp=env.bfs(s)
        s2=env.step(s,a); dn=env.bfs(s2)
        if dp is None or dn is None or dn!=dp-1:
            n+=1
            if n<=6:
                print(sid,'ok=',ok,'step',i+1,'a=',a,'dp=',dp,'dn=',dn,
                      'len=',len(R[sid]),'goal_mid=',any(True for _ in []))
            break
        s=s2
print('total first-bad steps:',n)
