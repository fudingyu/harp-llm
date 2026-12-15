import json, collections
from harpll.t1_value import T1Env
from harpll.t1_path import verify

recs={}
for l in open('data/pilot_v5/samples.jsonl'):
    r=json.loads(l); recs[r['sample_id']]=r

D={'20261113':['out_t1_value/filter_actions.json','out_t1_value_rest_s13/filter_actions.json'],
   '20261114':['out_t1_value_s14/filter_actions.json','out_t1_value_rest_s14/filter_actions.json'],
   '20261115':['out_t1_value_s15/filter_actions.json','out_t1_value_rest_s15/filter_actions.json']}
SPLITS=['iid_val','iid_test','ood_comp','counterfactual','ood_len','ood_style']
tot=collections.defaultdict(lambda:[0,0])
tmpl=collections.defaultdict(lambda:[0,0])
style=collections.defaultdict(lambda:[0,0])
for seed,files in D.items():
    dd={}
    for f in files:
        dd.update(json.load(open(f,encoding='utf-8')))
    line=[]
    for sp in SPLITS:
        ids=[k for k in dd if not k.startswith('__') and recs[k]['split_role']==sp and recs[k]['family']=='T1']
        ok=0
        for sid in ids:
            v=verify(recs[sid]['params'], dd[sid])
            good=bool(v['ok'] and v.get('optimal'))
            ok+=good
            if sp=='ood_len':
                t=recs[sid]['template_id']; tmpl[t][0]+=good; tmpl[t][1]+=1
            if sp=='ood_style':
                st=recs[sid].get('style'); style[st][0]+=good; style[st][1]+=1
        tot[sp][0]+=ok; tot[sp][1]+=len(ids)
        line.append(f'{sp}={ok}/{len(ids)}')
    print(seed,' '.join(line),flush=True)
print('TOTAL',' '.join(f'{sp}={tot[sp][0]}/{tot[sp][1]}' for sp in SPLITS),flush=True)
print('ood_len 逐模板:', {k.split('-')[-2]:f'{v[0]}/{v[1]}' for k,v in sorted(tmpl.items())},flush=True)
print('ood_style 逐风格:', {k:f'{v[0]}/{v[1]}' for k,v in sorted(style.items(), key=lambda x:-x[1][1])},flush=True)
