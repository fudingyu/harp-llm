import json, statistics, collections
def load(p, split):
    r=[json.loads(l) for l in open('/root/harpll_cot_env/'+p+'/samples.jsonl',encoding='utf-8')]
    return [x for x in r if x['split_role']==split and x['family']=='T1']
ra=load('data/rooms_aligned','train')
dp=load('data/ood_len3','ood_len3')
print('%-18s %5s %8s %8s %10s %8s'%('set','n','topt','detour','n_obs','grid_h'))
for name,S in [('rooms_aligned',ra),('deep rooms',[x for x in dp if 'rooms' in x['struct_id']['template_id']])]:
    if not S: continue
    L=[x['complexity']['path_len'] for x in S]
    d=[x['complexity'].get('detour') or 0 for x in S]
    o=[x['complexity'].get('n_obstacles') or 0 for x in S]
    h=[x['params']['h'] for x in S]
    print('%-18s %5d %8.0f %8.0f %10.0f %8.0f'%(
        name,len(S),statistics.median(L),statistics.median(d),
        statistics.median(o),statistics.median(h)))
    print('     topt 分布:',dict(sorted(collections.Counter((x['complexity']['path_len']//4)*4 for x in S).items())))
