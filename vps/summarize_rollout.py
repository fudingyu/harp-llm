import json, collections
from harpll.t1_value import T1Env
from harpll.t1_path import verify

recs={}
for l in open('data/pilot_v5/samples.jsonl'):
    r=json.loads(l); recs[r['sample_id']]=r
GATE={'20261113':'out_t1_gate_s13/filter_actions.json',
      '20261114':'out_t1_gate_s14/filter_actions.json',
      '20261115':'out_t1_gate_s15/filter_actions.json'}
RO={'20261113':'out_t1_rollout2_20261113/filter_actions.json',
    '20261114':'out_t1_rollout2_20261114/filter_actions.json',
    '20261115':'out_t1_rollout2_20261115/filter_actions.json'}

def okmap(dd, sp):
    m={}
    for k in dd:
        if k.startswith('__'): continue
        r=recs[k]
        if r['split_role']!=sp or r['family']!='T1': continue
        v=verify(r['params'],dd[k]); m[k]=bool(v['ok'] and v.get('optimal'))
    return m

tot=collections.defaultdict(lambda:[0,0])
for seed in GATE:
    G=json.load(open(GATE[seed],encoding='utf-8'))
    R=json.load(open(RO[seed],encoding='utf-8'))
    line=[]
    for sp in ['ood_len','ood_comp']:
        mg=okmap(G,sp); mr=okmap(R,sp)
        gain=[k for k in mg if not mg[k] and mr.get(k)]
        loss=[k for k in mg if mg[k] and not mr.get(k)]
        tot[sp][0]+=sum(mr.values()); tot[sp][1]+=len(mr)
        line.append(f'{sp}: gate {sum(mg.values())}/{len(mg)} rollout {sum(mr.values())}/{len(mr)} (+{len(gain)}/-{len(loss)})')
    print(seed,' | '.join(line),flush=True)
print('TOTAL',' | '.join(f'{sp}: rollout {tot[sp][0]}/{tot[sp][1]}' for sp in tot),flush=True)

# ood_len 逐模板/逐长度 + 残余首错分解
tm=collections.defaultdict(lambda:[0,0]); bn=collections.defaultdict(lambda:[0,0])
cls=collections.Counter()
for seed in GATE:
    R=json.load(open(RO[seed],encoding='utf-8'))
    for k in R:
        if k.startswith('__'): continue
        r=recs[k]
        if r['split_role']!='ood_len' or r['family']!='T1': continue
        v=verify(r['params'],R[k]); ok=bool(v['ok'] and v.get('optimal'))
        t=r['template_id'].split('-')[-2]; gl=len(r['answer']['actions'])
        tm[t][0]+=ok; tm[t][1]+=1
        b='15-16' if gl<=16 else ('17-18' if gl<=18 else ('19-21' if gl<=21 else '>=22'))
        bn[b][0]+=ok; bn[b][1]+=1
        if ok: continue
        env=T1Env(r['params']); s=env.init_state()
        def man(st): return abs(st[0]-env.goal[0])+abs(st[1]-env.goal[1])
        for a in R[k]:
            dp=env.bfs(s); legal=env.legal(s)
            m1={x: man(env.step(s,x)) for x in legal}
            mmin=min(m1.values())
            cand=[x for x in legal if m1[x]==mmin] if (mmin<man(s) and not env.gate) else legal
            s2=env.step(s,a); dn=env.bfs(s2)
            if dp is None or dn is None or dn!=dp-1:
                good=[x for x in legal if env.bfs(env.step(s,x)) is not None and dp is not None
                      and env.bfs(env.step(s,x))==dp-1]
                ncand=len(cand)
                if ncand==1: cls['heuristic_unique(绕墙/误导)']+=1
                elif good: cls['tie_rollout_missed']+=1
                else: cls['tie_no_good']+=1
                cls[('gate模板' if env.gate else '非gate')]+=1
                break
            s=s2
print('ood_len 逐模板 rollout:', {k:f'{v[0]}/{v[1]}' for k,v in sorted(tm.items())},flush=True)
print('ood_len 逐长度 rollout:', {k:f'{v[0]}/{v[1]}' for k,v in sorted(bn.items())},flush=True)
print('残余首错分解:', dict(cls),flush=True)
