# -*- coding: utf-8 -*-
"""rollout 破并列的翻车风险(零 GPU):
对成功路径上每个"模型在曼哈顿并列里做了选择"的步, 看 rollout 规则
是否会改选; 改选的那个是否 BFS 错(=会翻车)。
"""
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
    s=s0; seen={s0}
    for _ in range(max_steps):
        if env.is_goal(s): return 10**6   # 到目标=最优信号
        legal=[a for a in env.legal(s) if env.step(s,a) not in seen]
        if not legal: return -10**6
        ms={a: abs(env.step(s,a)[0]-env.goal[0])+abs(env.step(s,a)[1]-env.goal[1])
            for a in legal}
        cur=abs(s[0]-env.goal[0])+abs(s[1]-env.goal[1])
        m=min(ms.values())
        if m>=cur: return 0
        a=min([x for x in legal if ms[x]==m])
        s=env.step(s,a); seen.add(s)
        # 存活步数计分
    return 0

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
            # 模型实际选了 a; 若 a 在并列(cand>1 且 a∈cand)则考察 rollout 是否改选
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
                    tag='switch_to_good' if pick[0] in good else 'switch_to_bad'
                    agg[tag]+=1
                    if not ok: agg['on_fail_path']+=1
                    else: agg['on_ok_path']+=1
                    agg[tag+('_okpath' if ok else '_failpath')]+=1
            s=env.step(s,a)
print(dict(agg), flush=True)
