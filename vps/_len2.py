# -*- coding: utf-8 -*-
import json
recs=[json.loads(l) for l in open('data/pilot_v8/samples.jsonl',encoding='utf-8')]
tr=[r for r in recs if r.get('split_role')=='train' and r.get('family')=='T1']
lens=[len((r.get('answer') or {}).get('actions') or []) for r in tr]
lens=[x for x in lens if x>0]
lens.sort()
print('train T1 answer.actions: n=%d min=%d med=%d max=%d'%(
    len(lens),lens[0],lens[len(lens)//2],lens[-1]))
# 有没有 dagger_prefix / trajectory 更长的
mx=max(lens)
print('>15 步的训练样本数:',sum(1 for x in lens if x>15))
print('>20 步:',sum(1 for x in lens if x>20))
