import json, os, collections
for d in ['data/bsft','data/pilot_v8','data/t2long','data/t2long2','data/ood_len2']:
    p=os.path.join(d,'samples.jsonl')
    if not os.path.exists(p):
        print(d,'MISSING'); continue
    recs=[json.loads(l) for l in open(p,encoding='utf-8')]
    t1=[r for r in recs if r.get('family')=='T1']
    if not t1:
        print(d,'no T1'); continue
    L=[r.get('complexity',{}).get('path_len') for r in t1]
    L=[x for x in L if x]
    L.sort()
    print('%-16s T1 n=%4d  min=%2d med=%2d max=%2d'%(d,len(L),L[0],L[len(L)//2],L[-1]))
