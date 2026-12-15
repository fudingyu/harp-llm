import json
recs=[json.loads(l) for l in open('data/s3_v8/samples.jsonl',encoding='utf-8')]
tr=[r for r in recs if r.get('split_role')=='train' and 'nl_frontier' in r.get('views',{})]
print('rows with nl_frontier:',len(tr))
import collections
c=collections.Counter()
lens=[]
for r in tr:
    t=r['views']['nl_frontier']
    lens.append(len(t))
    n=t.count('\u7b2c')  # 层数行数粗估
    c[n]+=1
lens.sort()
print('char len: min=%d med=%d max=%d'%(lens[0],lens[len(lens)//2],lens[-1]))
print('layer-line counts (top):',c.most_common(8))
r=tr[0]
t=r['views']['nl_frontier']
print('--- sample head ---')
print(repr(t[:400]))
print('--- tail ---')
print(repr(t[-300:]))
