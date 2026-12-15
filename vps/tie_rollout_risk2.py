# -*- coding: utf-8 -*-
"""分级 rollout 计分(与可行性同口径: (到目标, 存活降距步数))的翻车风险。"""
import json, collections
from harpll.t1_value import T1Env
from harpll.t1_path import verify

recs={}
for l in open('data/pilot_v5/samples.jsonl'):
    r=json.loads(l); recs[r['sample_id']]=r
GATE={'20261113':'out_t1_gate_s13/filter_actions.json',
      '20261114':'out_t1_gate_s14/filter_actions.json',
      '20261115':'out_t1_gate_s15/filter_actions.json'}

def rollout(env, s0, max_steps=60):
    s=s0; seen={s0}; n=0
    for _ in range(max_steps):
        if env.is_goal(s): return (1, n)
        legal=[a for a in env.legal(s) if env.step(s,a) not in seen]
        if not legal: return (0, n)
        cur=abs(s[0]-env.goal[0])+abs(s[1]-env.goal[1])
        ms={a: abs(env.step(s,a)[0]-env.goal[0])+abs(env.step(s,a)[1]-env.goal[1])
            for a in legal}
        m=min(ms.values())
        if m>=cur: return (0, n)
        a=min(x for x in legal if ms[x]==m)
        s=env.step(s,a); seen.add(s); n+=1
    return (0, n)

agg=collections.Counter()
for seed,p in GATE.items():
    G=json.load(open(p,encoding='utf-8'))
    for k in G:
        if k.startswith('__'): continue
        r=recs[k]
        if r['split_role']!='ood_len' or r['family']!='T1' or r['params'].get('gate'): continue
        v=verify(r['params'],G[k])
        ok=bool(v['ok'] and v.get('optimal'))
        env=T1Env(r['params']); s=env.init_state()
        def man(st): return abs(st[0]-env.goal[0])+abs(st[1]-env.goal[1])
        for a in G[k]:
            legal=env.legal(s); mp=man(s)
            m1={x: man(env.step(s,x)) for x in legal}
            mmin=min(m1.values())
            cand=[x for x in legal if m1[x]==mmin] if mmin<mp else legal
            if len(cand)>1 and a in cand:
                sc={x: rollout(env, env.step(s,x)) for x in cand}
                best=max(sc.values())
                pick=[x for x in cand if sc[x]==best]
                agg['tie_steps']+=1
                if len(pick)==1 and pick[0]!=a:
                    agg['would_switch']+=1
                    dp=env.bfs(s)
                    good=[x for x in legal if env.bfs(env.step(s,x)) is not None
                          and dp is not None and env.bfs(env.step(s,x))==dp-1]
                    tag='switch_to_good' if pick[0] in good else 'switch_to_BAD'
                    agg[tag]+=1
                    agg[tag+('_okpath' if ok else '_failpath')]+=1
            s=env.step(s,a)
print(dict(agg), flush=True)
