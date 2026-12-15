import json, os
for d in ['data/pilot_v8','data/s3_v8']:
    p=os.path.join(d,'samples.jsonl')
    if not os.path.exists(p):
        print(d,'MISSING'); continue
    recs=[json.loads(l) for l in open(p,encoding='utf-8')]
    tr=[r for r in recs if r.get('split_role')=='train']
    views={}
    for r in tr:
        for v in r.get('views',{}): views[v]=views.get(v,0)+1
    has_fr=sum(1 for r in tr if 'nl_frontier' in r.get('views',{}))
    print(d,'total=%d train=%d'%(len(recs),len(tr)))
    print('   views:',views,'nl_frontier=%d'%has_fr)
    fam={}
    for r in tr: fam[r.get('family')]=fam.get(r.get('family'),0)+1
    print('   families:',fam)
