# -*- coding: utf-8 -*-
"""MC 破并列可行性 v2(修复 dp 陈旧值 bug)。"""
import json, random, collections
from harpll.t1_value import T1Env
from harpll.t1_path import verify

recs={}
for l in open('data/pilot_v5/samples.jsonl'):
    r=json.loads(l); recs[r['sample_id']]=r
RO={'20261113':'out_t1_rollout2_20261113/filter_actions.json',
    '20261114':'out_t1_rollout2_20261114/filter_actions.json',
    '20261115':'out_t1_rollout2_20261115/filter_actions.json'}

K=48; CAP=80

def mc(env, s0, rng):
    wins=0; dec=0.0
    m0=abs(s0[0]-env.goal[0])+abs(s0[1]-env.goal[1])
    for _ in range(K):
        s=s0; seen={s0}
        for _ in range(CAP):
            if env.is_goal(s):
                wins+=1; dec+=m0; break
            acts=[a for a in env.legal(s) if env.step(s,a) not in seen]
            if not acts: break
            s=env.step(s, rng.choice(acts)); seen.add(s)
        if not env.is_goal(s):
            me=abs(s[0]-env.goal[0])+abs(s[1]-env.goal[1])
            dec += m0-me
    return (wins/K, dec/K)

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
            dp=env.bfs(s)                      # 每步都算, 修复陈旧值 bug
            legal=env.legal(s); mp=man(s)
            if not env.gate:
                m1={x: man(env.step(s,x)) for x in legal}
                mmin=min(m1.values())
                cand=[x for x in legal if m1[x]==mmin] if mmin<mp else legal
            else:
                cand=legal
            key=r['template_id'].split('-')[-2]
            good=[x for x in legal if env.bfs(env.step(s,x)) is not None
                  and dp is not None and env.bfs(env.step(s,x))==dp-1]
            if len(cand)>1 and a in cand:
                rng=random.Random(f"mc:{sid}:{i}")
                sc={x: mc(env, env.step(s,x), rng) for x in cand}
                best=max(sc.values())
                pick=[x for x in cand if sc[x]==best]
                agg['tie_steps']+=1
                if len(pick)==1 and pick[0]!=a:
                    t='good' if pick[0] in good else 'BAD'
                    agg['switch_'+t+('_ok' if ok else '_fail')]+=1
                    per_t[key]['switch_'+t]+=1
                elif len(pick)==1:
                    agg['mc_agree']+=1
                else:
                    agg['mc_tie_among']+=1
            s2=env.step(s,a); dn=env.bfs(s2)
            if (not fe) and (dp is None or dn is None or dn!=dp-1):
                fe=True
                per_t[key]['first_err']+=1
                if len(cand)>1:
                    rng=random.Random(f"mc:{sid}:{i}")
                    sc={x: mc(env, env.step(s,x), rng) for x in cand}
                    best=max(sc.values())
                    top1=[x for x in cand if sc[x]==best]
                    g='fe_mc_good' if (len(top1)==1 and top1[0] in good) else 'fe_mc_miss'
                    agg[g]+=1; per_t[key][g]+=1
                else:
                    agg['fe_unique']+=1
            s=s2
print(dict(agg), flush=True)
for t,c in sorted(per_t.items()):
    print(t, dict(c), flush=True)
