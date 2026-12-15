# -*- coding: utf-8 -*-
"""并列失败处 rollout 信号可行性(零 GPU)。
对 v5 门控残余 57 条失败的首错状态: 门控候选=曼哈顿最小合法动作(并列),
正确分支=BFS 距离减 1 的动作(仅诊断)。对每个候选做"纯曼哈顿 novisit
贪心 rollout"(零模型), 看简单规则能否把正确分支排前。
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
    """novisit 贪心曼哈顿: 每步选使曼哈顿最小的未访问合法动作; 无改进则停。"""
    s=s0; seen={s0}; n_dec=0; best=abs(s0[0]-env.goal[0])+abs(s0[1]-env.goal[1])
    for _ in range(max_steps):
        if env.is_goal(s): return dict(steps=n_dec, goal=True, man=0)
        legal=[a for a in env.legal(s) if env.step(s,a) not in seen]
        if not legal: break
        ms={a: abs(env.step(s,a)[0]-env.goal[0])+abs(env.step(s,a)[1]-env.goal[1])
            for a in legal}
        m=min(ms.values())
        cur=abs(s[0]-env.goal[0])+abs(s[1]-env.goal[1])
        if m>=cur: break
        a=min([x for x in legal if ms[x]==m])  # 确定性: 字典序
        s=env.step(s,a); seen.add(s); n_dec+=1; best=m
    return dict(steps=n_dec, goal=False, man=best)

stats=collections.Counter(); per_rule=collections.Counter()
examples=[]
for seed,p in GATE.items():
    G=json.load(open(p,encoding='utf-8'))
    for k in G:
        if k.startswith('__'): continue
        r=recs[k]
        if r['split_role']!='ood_len' or r['family']!='T1': continue
        v=verify(r['params'],G[k])
        if v['ok'] and v.get('optimal'): continue
        env=T1Env(r['params']); s=env.init_state()
        def man(st): return abs(st[0]-env.goal[0])+abs(st[1]-env.goal[1])
        for a in G[k]:
            dp=env.bfs(s); mp=man(s); legal=env.legal(s)
            good=[x for x in legal if env.bfs(env.step(s,x)) is not None and dp is not None
                  and env.bfs(env.step(s,x))==dp-1]
            m1={x: man(env.step(s,x)) for x in legal}
            mmin=min(m1.values())
            cand=[x for x in legal if m1[x]==mmin] if (mmin<mp and not env.gate) else legal
            s2=env.step(s,a); dn=env.bfs(s2)
            if dp is None or dn is None or dn!=dp-1:
                stats['fail_states']+=1
                if len(cand)<2: stats['cand<2']+=1; break
                # rollout 每个候选
                ro={x: rollout(env, env.step(s,x)) for x in cand}
                # 正确性: x 是否 BFS 减 1
                corr=[x for x in cand if x in good]
                if not corr:
                    stats['no_good_in_cand']+=1; break
                # 规则评估(把 corr 至少一个排到非 corr 之前算对)
                def top1(rule):
                    return max(cand, key=lambda x: rule(ro[x]))
                r1=top1(lambda z:(z['goal'], z['steps']))       # 先到目标,再远
                r2=top1(lambda z: z['steps'])                    # 存活最长
                r3=top1(lambda z: (-z['man'], z['goal']))        # 曼哈顿更低
                ok1=int(r1 in corr); ok2=int(r2 in corr); ok3=int(r3 in corr)
                per_rule['R1_goal']+=ok1; per_rule['R2_steps']+=ok2
                per_rule['R3_man']+=ok3; per_rule['n']+=1
                t=r['template_id'].split('-')[-2]
                examples.append((t, len(cand), ok1, ok2, ok3,
                                 {x:(ro[x]['steps'],ro[x]['goal'],ro[x]['man'],
                                     x in corr) for x in cand}))
                break
            s=s2
print('fail states with cand>=2 evaluated:', dict(per_rule), flush=True)
print('skipped:', dict(stats), flush=True)
agg=collections.defaultdict(collections.Counter)
for t,nc,o1,o2,o3,_ in examples:
    agg[t]['n']+=1; agg[t]['R1']+=o1; agg[t]['R2']+=o2; agg[t]['R3']+=o3
for t,c in sorted(agg.items()):
    print(t, dict(c), flush=True)
for e in examples[:8]:
    print(e, flush=True)
