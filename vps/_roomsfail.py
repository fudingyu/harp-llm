import json, collections, sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import T1Env

recs={r['sample_id']:r for r in
      (json.loads(l) for l in open('/root/harpll_cot_env/data/ood_len3/samples.jsonl',encoding='utf-8'))
      if r['split_role']=='ood_len3'}
d=json.load(open('/root/harpll_cot_env/out_mix/M50_derail.json',encoding='utf-8'))
per=d['per_problem']
rooms=[p for p in per if recs.get(p['sid'],{}).get('struct_id',{}).get('template_id')=='T1-rooms-01']
print('M50 rooms n=%d success=%d'%(len(rooms),sum(1 for p in rooms if p['success'])))
print()
print('%-22s %5s %6s %8s %8s %8s'%('sid','topt','succ','derail','d_pkeep','d_conflict'))
for p in rooms:
    print('%-22s %5d %6d %8s %8.4f %8s'%(
        p['sid'][:22], p['topt'], p['success'],
        p.get('derail_step'), p.get('derail_p_keep') or 0, p.get('derail_conflict')))
# 失败题的 derail 类型
dforced=sum(1 for p in rooms if p.get('derail_step') and p.get('derail_forced'))
print()
print('rooms 失败题中 derail_at_forced=%d / %d'%(dforced, sum(1 for p in rooms if p.get('derail_step'))))
