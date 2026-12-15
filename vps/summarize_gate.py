import json, collections
from harpll.t1_value import T1Env
from harpll.t1_path import verify

recs={}
for l in open('data/pilot_v5/samples.jsonl'):
    r=json.loads(l); recs[r['sample_id']]=r

LEGAL={'20261113':['out_t1_value/filter_actions.json','out_t1_value_rest_s13/filter_actions.json'],
       '20261114':['out_t1_value_s14/filter_actions.json','out_t1_value_rest_s14/filter_actions.json'],
       '20261115':['out_t1_value_s15/filter_actions.json','out_t1_value_rest_s15/filter_actions.json']}
GATE={'20261113':'out_t1_gate_s13/filter_actions.json',
      '20261114':'out_t1_gate_s14/filter_actions.json',
      '20261115':'out_t1_gate_s15/filter_actions.json'}
SPLITS=['iid_test','ood_comp','ood_len','ood_style']

def okmap(dd, sp):
    m={}
    for k in dd:
        if k.startswith('__'): continue
        r=recs[k]
        if r['split_role']!=sp or r['family']!='T1': continue
        v=verify(r['params'],dd[k]); m[k]=bool(v['ok'] and v.get('optimal'))
    return m

def binlen(n):
    if n<=16: return '15-16'
    if n<=18: return '17-18'
    if n<=21: return '19-21'
    return '>=22'

tots=collections.defaultdict(lambda:[0,0,0,0])  # legal ok/n, gate ok/n
for seed in ['20261113','20261114','20261115']:
    L={}
    for f in LEGAL[seed]: L.update(json.load(open(f,encoding='utf-8')))
    G=json.load(open(GATE[seed],encoding='utf-8'))
    line=[]
    for sp in SPLITS:
        ml=okmap(L,sp); mg=okmap(G,sp)
        a,b=sum(ml.values()),len(ml); c,d=sum(mg.values()),len(mg)
        tots[sp][0]+=a; tots[sp][1]+=b; tots[sp][2]+=c; tots[sp][3]+=d
        gain=[k for k in ml if not ml[k] and mg.get(k)]
        loss=[k for k in ml if ml[k] and not mg.get(k)]
        line.append(f'{sp}: legal {a}/{b} gate {c}/{d} (+{len(gain)}/-{len(loss)})')
    print(seed,' | '.join(line),flush=True)
print('TOTAL', ' | '.join(f'{sp}: legal {tots[sp][0]}/{tots[sp][1]} gate {tots[sp][2]}/{tots[sp][3]}'
      for sp in SPLITS),flush=True)

# ood_len 逐模板/逐长度(合并三 seed)
tm=collections.defaultdict(lambda:[0,0,0,0]); bn=collections.defaultdict(lambda:[0,0,0,0])
for seed in ['20261113','20261114','20261115']:
    G=json.load(open(GATE[seed],encoding='utf-8'))
    L={}
    for f in LEGAL[seed]: L.update(json.load(open(f,encoding='utf-8')))
    for k in G:
        if k.startswith('__'): continue
        r=recs[k]
        if r['split_role']!='ood_len' or r['family']!='T1': continue
        vg=verify(r['params'],G[k]); og=bool(vg['ok'] and vg.get('optimal'))
        vl=verify(r['params'],L[k]); ol=bool(vl['ok'] and vl.get('optimal'))
        t=r['template_id'].split('-')[-2]; gl=len(r['answer']['actions'])
        for M,key in ((tm,t),(bn,binlen(gl))):
            M[key][0]+=ol; M[key][1]+=1; M[key][2]+=og; M[key][3]+=1
print('ood_len 逐模板 legal vs gate:', {k:f'{v[0]}/{v[1]} vs {v[2]}/{v[3]}' for k,v in sorted(tm.items())},flush=True)
print('ood_len 逐长度 legal vs gate:', {k:f'{v[0]}/{v[1]} vs {v[2]}/{v[3]}' for k,v in sorted(bn.items())},flush=True)

# gate 失败首错分类(ood_len, 三 seed)
cls=collections.Counter(); mancmp=collections.Counter()
for seed in ['20261113','20261114','20261115']:
    G=json.load(open(GATE[seed],encoding='utf-8'))
    for k in G:
        if k.startswith('__'): continue
        r=recs[k]
        if r['split_role']!='ood_len' or r['family']!='T1': continue
        v=verify(r['params'],G[k]); ok=bool(v['ok'] and v.get('optimal'))
        if ok: continue
        env=T1Env(r['params']); s=env.init_state()
        def man(st): return abs(st[0]-env.goal[0])+abs(st[1]-env.goal[1])
        for a in G[k]:
            dp=env.bfs(s); mp=man(s); legal=env.legal(s)
            good=[x for x in legal if env.bfs(env.step(s,x)) is not None and dp is not None
                  and env.bfs(env.step(s,x))==dp-1]
            s2=env.step(s,a); dn=env.bfs(s2); mn=man(s2)
            if dp is None or dn is None or dn!=dp-1:
                cls['d+1' if (dp is not None and dn==dp+1) else ('d0' if dn==dp else 'other/none')]+=1
                cls['good_exists' if good else 'no_good']+=1
                if good:
                    mb=min(man(env.step(s,x)) for x in good)
                    mancmp['chosen_man_lower' if mn<mp else ('chosen_man_equal' if mn==mp else 'chosen_man_higher')]+=1
                    mancmp['good_man_lower' if mb<mp else ('good_man_equal' if mb==mp else 'good_man_higher')]+=1
                break
            s=s2
print('gate 失败首错:', dict(cls), flush=True)
print('gate 失败首错 曼哈顿对照:', dict(mancmp), flush=True)
