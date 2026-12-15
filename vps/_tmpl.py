import json, collections
paths={'M50':'/root/harpll_cot_env/out_mix/M50_derail.json',
       'best':'/root/harpll_cot_env/out_s3/best_derail.json'}
recs=[json.loads(l) for l in open('/root/harpll_cot_env/data/ood_len3/samples.jsonl',encoding='utf-8')]
info={r['sample_id']:(r['struct_id']['template_id'], r['complexity']['path_len'],
                      r['complexity'].get('detour'), r['complexity'].get('n_obstacles'))
      for r in recs if r['split_role']=='ood_len3'}
for tag,p in paths.items():
    try: d=json.load(open(p,encoding='utf-8'))
    except Exception as e: print(tag,'ERR',e); continue
    agg=collections.defaultdict(lambda:[0,0])
    for row in d['per_problem']:
        sid=row['sid']
        if sid not in info: continue
        t,_,_,_=info[sid]
        agg[t][0]+=1 if row['success'] else 0
        agg[t][1]+=1
    print('===',tag)
    for t in sorted(agg):
        ok,n=agg[t]
        print('  %-16s %d/%d = %.2f'%(t,ok,n,ok/n if n else 0))
