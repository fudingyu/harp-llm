import json, collections
from harpll.t1_value import T1Env
from harpll.t1_path import verify

recs={}
for l in open('data/pilot_v5/samples.jsonl'):
    r=json.loads(l); recs[r['sample_id']]=r
GATE={'20261113':'out_t1_gate_s13/filter_actions.json',
      '20261114':'out_t1_gate_s14/filter_actions.json',
      '20261115':'out_t1_gate_s15/filter_actions.json'}
per=collections.defaultdict(collections.Counter)
for seed,p in GATE.items():
    G=json.load(open(p,encoding='utf-8'))
    for k in G:
        if k.startswith('__'): continue
        r=recs[k]
        if r['split_role']!='ood_len' or r['family']!='T1': continue
        v=verify(r['params'],G[k])
        if v['ok'] and v.get('optimal'): continue
        env=T1Env(r['params']); s=env.init_state(); t=r['template_id'].split('-')[-2]
        def man(st): return abs(st[0]-env.goal[0])+abs(st[1]-env.goal[1])
        for a in G[k]:
            dp=env.bfs(s); mp=man(s); legal=env.legal(s)
            good=[x for x in legal if env.bfs(env.step(s,x)) is not None and dp is not None
                  and env.bfs(env.step(s,x))==dp-1]
            s2=env.step(s,a); dn=env.bfs(s2); mn=man(s2)
            if dp is None or dn is None or dn!=dp-1:
                per[t]['fail']+=1
                mmin=min(man(env.step(s,x)) for x in legal)
                ncand=sum(1 for x in legal if man(env.step(s,x))==mmin)
                per[t]['gate_active' if mmin<mp else 'fallback']+=1
                per[t]['n_min=%d'%min(ncand,4)]+=1
                if good:
                    mb=min(man(env.step(s,x)) for x in good)
                    if mn<mb: per[t]['chosen_min<good']+=1
                    elif mn==mb: per[t]['tie']+=1
                    else: per[t]['chosen_min>good']+=1
                break
            s=s2
for t,c in sorted(per.items()):
    print(t, dict(c), flush=True)
