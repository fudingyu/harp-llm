import json, collections
# 训练集(短+长)的 detour 分布 vs 深带
def load(p, split):
    r=[json.loads(l) for l in open('/root/harpll_cot_env/'+p+'/samples.jsonl',encoding='utf-8')]
    return [x for x in r if x['split_role']==split and x['family']=='T1']

tr = load('data/pilot_v8','train')
lg = load('data/long_train','train')
dp = load('data/ood_len3','ood_len3')

print('=== 训练集(短 pilot_v8) 各模板 n 与 detour 分布 ===')
c=collections.Counter(x['struct_id']['template_id'] for x in tr)
print('  模板计数:',dict(c))
print()
for name,S in [('train_short',tr),('train_long',lg),('deep',dp)]:
    d=sorted((x['complexity'].get('detour') or 0) for x in S)
    print('%-12s n=%4d detour: min=%2d p25=%2d med=%2d p75=%2d max=%2d'%(
        name,len(d),d[0],d[len(d)//4],d[len(d)//2],d[3*len(d)//4],d[-1]))
print()
# 深带 rooms 的 detour 在训练集里的覆盖
rm=[x for x in dp if x['struct_id']['template_id']=='T1-rooms-01']
rmd=sorted((x['complexity'].get('detour') or 0) for x in rm)
print('深带 rooms detour:',rmd)
lg_rm=sorted((x['complexity'].get('detour') or 0) for x in lg if x['struct_id']['template_id']=='T1-rooms-01')
print('长程 rooms detour:',lg_rm)
print('长程 rooms 里 detour>=10 的题数:',sum(1 for x in lg_rm if x>=10),'/',len(lg_rm))
