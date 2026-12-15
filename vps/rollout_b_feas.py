# -*- coding: utf-8 -*-
"""侧步 rollout 可行性(零 GPU): 在确定性贪心 rollout 上允许 B 次不降距
绕步(仍 novisit), 评估 (a) 35 条 missed 首错能否修复 (b) 现有 478 个
好替换是否保住 (c) ok 路径翻车率。
对照 B=1/2/3 三档, 选优者再上 GPU。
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

def roll(env, s0, B, cap=80):
    """novisit 贪心曼哈顿 + B 次侧步预算。返回 (goal, 降距数)。"""
    s=s0; seen={s0}; n=0; b=B
    m0=abs(s0[0]-env.goal[0])+abs(s0[1]-env.goal[1])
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

def greedy_top1(env, cand, s, B):
    sc={x: roll(env, env.step(s,x), B) for x in cand}
    best=max(sc.values())
    return [x for x in cand if sc[x]==best]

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
            key=r['template_id'].split('-')[-2]
            for B in (1,2,3):
                pick=greedy_top1(env, cand, s, B)
                if len(pick)==1 and pick[0]!=a:
                    t='good' if pick[0] in good else 'BAD'
                    agg[f'B{B}_switch_'+t+('_ok' if ok else '_fail')]+=1
            s2=env.step(s,a); dn=env.bfs(s2)
            if (not fe) and (dp is None or dn is None or dn!=dp-1):
                fe=True
                per_t[key]['first_err']+=1
                if len(cand)>1:
                    for B in (1,2,3):
                        pick=greedy_top1(env, cand, s, B)
                        g='good' if (len(pick)==1 and pick[0] in good) else 'miss'
                        agg[f'B{B}_fe_'+g]+=1
                        per_t[key][f'B{B}_fe_'+g]+=1
            s=s2
print(dict(agg), flush=True)
for t,c in sorted(per_t.items()):
    print(t, dict(c), flush=True)
