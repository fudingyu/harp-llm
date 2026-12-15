import json, statistics, collections
def load(p, split=None):
    r=[json.loads(l) for l in open('/root/harpll_cot_env/'+p+'/samples.jsonl',encoding='utf-8')]
    return [x for x in r if (split is None or x['split_role']==split) and x['family']=='T1']

tr=load('data/detour_train','train')
dp=load('data/ood_len3','ood_len3')
print('%-22s %5s %10s %10s %10s %10s'%('set/tmpl','n','topt_med','det_med','obs_med','h_med'))
for name,S in [('detour_train',tr),('ood_len3(deep)',dp)]:
    for t in ['T1-rooms-01','T1-corridor-01']:
        sub=[x for x in S if x['struct_id']['template_id']==t]
        if not sub: continue
        L=[x['complexity']['path_len'] for x in sub]
        d=[x['complexity'].get('detour') or 0 for x in sub]
        o=[x['complexity'].get('n_obstacles') or 0 for x in sub]
        h=[x['params']['h'] for x in sub]
        print('%-22s %5d %10.0f %10.0f %10.0f %10.0f'%(
            name+'/'+t.replace('T1-',''),len(sub),
            statistics.median(L),statistics.median(d),
            statistics.median(o),statistics.median(h)))
