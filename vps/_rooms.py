import json, sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import T1Env

for tag,data,split in [('train','data/pilot_v8','train'),
                       ('long','data/long_train','train'),
                       ('deep','data/ood_len3','ood_len3')]:
    recs=[json.loads(l) for l in open('/root/harpll_cot_env/'+data+'/samples.jsonl',encoding='utf-8')]
    pool=[r for r in recs if r['split_role']==split and r['family']=='T1']
    for tmpl in ['T1-rooms-01','T1-corridor-01','T1-gate-01']:
        sub=[r for r in pool if r['struct_id']['template_id']==tmpl]
        if not sub: continue
        L=sorted(r['complexity']['path_len'] for r in sub if r['complexity']['path_len'])
        det=[r['complexity'].get('detour') or 0 for r in sub]
        obs=[r['complexity'].get('n_obstacles') or 0 for r in sub]
        h=[r['params']['h'] for r in sub]
        if not L: continue
        print('%-6s %-16s n=%4d topt[%2d-%2d med %2d] det_med=%d obs_med=%d h_med=%d'%(
            tag,tmpl.replace('T1-',''),len(sub),L[0],L[-1],L[len(L)//2],
            sorted(det)[len(det)//2],sorted(obs)[len(obs)//2],sorted(h)[len(h)//2]))
    print()
