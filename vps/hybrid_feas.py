# -*- coding: utf-8 -*-
"""混合破并列可行性(零 GPU): 严格 rollout 平局的状态才用侧步(B=2)rollout。
(a) 35 条 missed 首错中, 严格平局的有哪些, 侧步能否排对
(b) ok 路径上严格平局状态有多少, 侧步翻车多少
"""
import json, collections
from harpll.t1_value import T1Env
from harpll.t1_path import verify

recs={}
for l in open('data/pilot_v5/samples.jsonl'):
    r=json.loads(l); recs[r['sample_id']]=r
RO={'20261113':'out_t1_rollout2_20261113/filter_actions.json',
    '20261114':'out_t1_rollout2_20261114/filter_actions.json',
    '20261115':'out_t1_rollout2_20261115/filter_actions.json'}

def roll(env, s0, B=0, cap=80):
    s=s0; seen={s0}; n=0; b=B
    for _ in range(cap):
        if env.is_goal(s): return (1, n)
        legal=[a for a in env.legal(s) if env.step(s,a) not in seen]
        if not legal: return (0, n)
        ms={a: abs(env.step(s,a)[0]-env.goal[0])+abs(env.step(s,a)[1]-env.goal[1])
            for a in legal}
        cur=abs(s[0]-env.goal[0])+abs(s[1]-env.goal[1])
        m=min(ms.values())
        a=min(x for x in legal if ms[x]==m)
        s=env.step(s,a); seen.add(s)
        if m<cur: n+=1
        else:
            b-=1
            if b<0: return (0, n)
    return (0, n)

agg=collections.Counter(); per_t=collections.defaultdict(collections.Counter)
for seed,p in RO.items():
    R=json.load(open(p,encoding='utf-8'))
    for sid in R:
        if sid.startswith('__'): continue
        r=recs[sid]
        if r['split_role']!='ood_len' or r['family']!='T1': continue
        v=verify(r['params'],R[sid]); ok=bool(v['ok'] and v.get('optimal'))
        env=T1Env(r['params']); s=env.init_state()
        def man(st): return abs(st[0]-env.goal[0])+abs(st[1]-env.goal[1])
        fe=False
        for i,a in enumerate(R[sid]):
            dp=env.bfs(s); legal=env.legal(s); mp=man(s)
            if not env.gate:
                m1={x: man(env.step(s,x)) for x in legal}
                mmin=min(m1.values())
                cand=[x for x in legal if m1[x]==mmin] if mmin<mp else legal
            else:
                cand=legal
            good=[x for x in legal if env.bfs(env.step(s,x)) is not None
                  and dp is not None and env.bfs(env.step(s,x))==dp-1]
            if len(cand)>1 and a in cand:
                sc={x: roll(env, env.step(s,x), 0) for x in cand}
                best=max(sc.values())
                strict=[x for x in cand if sc[x]==best]
                if len(strict)==len(cand):   # 严格 rollout 完全平局
                    agg['strict_tie']+=1
                    sc2={x: roll(env, env.step(s,x), 2) for x in cand}
                    b2=max(sc2.values())
                    pick=[x for x in cand if sc2[x]==b2]
                    if len(pick)==1 and pick[0]!=a:
                        t='good' if pick[0] in good else 'BAD'
                        agg['hybrid_switch_'+t+('_ok' if ok else '_fail')]+=1
                        per_t[r['template_id'].split('-')[-2]]['h_'+t]+=1
            s2=env.step(s,a); dn=env.bfs(s2)
            if (not fe) and (dp is None or dn is None or dn!=dp-1):
                fe=True
                if len(cand)>1:
                    sc={x: roll(env, env.step(s,x), 0) for x in cand}
                    best=max(sc.values())
                    strict=[x for x in cand if sc[x]==best]
                    if len(strict)==len(cand):
                        agg['fe_strict_tie']+=1
                        sc2={x: roll(env, env.step(s,x), 2) for x in cand}
                        b2=max(sc2.values())
                        pick=[x for x in cand if sc2[x]==b2]
                        g='fe_hybrid_good' if (len(pick)==1 and pick[0] in good) else 'fe_hybrid_miss'
                        agg[g]+=1
                    else:
                        agg['fe_rollout_chose_wrong']+=1
            s=s2
print(dict(agg), flush=True)
for t,c in sorted(per_t.items()):
    print(t, dict(c), flush=True)
