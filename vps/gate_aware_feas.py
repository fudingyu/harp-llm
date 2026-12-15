# -*- coding: utf-8 -*-
"""gate 模板的开关感知 rollout 可行性(零 GPU)。
h(s) = 直距(已刷卡) 或 min(直距, 经开关+门到目标)——只用题面坐标。
(a) 6 条 gate 首错处, 开关感知门控+rollout 能否排对
(b) gate ok 路径并列处翻车率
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

def h(env, st):
    r,c,hs=st
    direct=abs(r-env.goal[0])+abs(c-env.goal[1])
    if env.gate is None: return direct
    if hs: return direct
    via=(abs(r-env.sw[0])+abs(c-env.sw[1])
         +abs(env.sw[0]-env.gc[0])+abs(env.sw[1]-env.gc[1])
         +abs(env.gc[0]-env.goal[0])+abs(env.gc[1]-env.goal[1]))
    return min(direct, via)

def roll(env, s0, cap=80):
    s=s0; seen={s0}; n=0; h0=h(env,s0)
    for _ in range(cap):
        if env.is_goal(s): return (1, n)
        legal=[a for a in env.legal(s) if env.step(s,a) not in seen]
        if not legal: return (0, n)
        hs={a: h(env, env.step(s,a)) for a in legal}
        cur=h(env,s)
        m=min(hs.values())
        if m>=cur: return (0, n)
        a=min(x for x in legal if hs[x]==m)
        s=env.step(s,a); seen.add(s); n+=1
    return (0, n)

agg=collections.Counter()
for seed,p in RO.items():
    R=json.load(open(p,encoding='utf-8'))
    for sid in R:
        if sid.startswith('__'): continue
        r=recs[sid]
        if r['split_role']!='ood_len' or r['family']!='T1' or not r['params'].get('gate'): continue
        v=verify(r['params'],R[sid]); ok=bool(v['ok'] and v.get('optimal'))
        env=T1Env(r['params']); s=env.init_state()
        for i,a in enumerate(R[sid]):
            dp=env.bfs(s); legal=env.legal(s)
            cur=h(env,s)
            hs={x: h(env, env.step(s,x)) for x in legal}
            mmin=min(hs.values())
            cand=[x for x in legal if hs[x]==mmin] if mmin<cur else legal
            good=[x for x in legal if env.bfs(env.step(s,x)) is not None
                  and dp is not None and env.bfs(env.step(s,x))==dp-1]
            if len(cand)>1 and a in cand:
                sc={x: roll(env, env.step(s,x)) for x in cand}
                best=max(sc.values())
                pick=[x for x in cand if sc[x]==best]
                if len(pick)==1 and pick[0]!=a:
                    t='good' if pick[0] in good else 'BAD'
                    agg['switch_'+t+('_ok' if ok else '_fail')]+=1
            s2=env.step(s,a); dn=env.bfs(s2)
            if dp is None or dn is None or dn!=dp-1:
                if len(cand)>1:
                    sc={x: roll(env, env.step(s,x)) for x in cand}
                    best=max(sc.values())
                    pick=[x for x in cand if sc[x]==best]
                    g='fe_good' if (len(pick)==1 and pick[0] in good) else 'fe_miss'
                    agg[g]+=1
                else:
                    agg['fe_unique']+=1
                break
            s=s2
print(dict(agg), flush=True)
