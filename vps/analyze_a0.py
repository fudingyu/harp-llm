import json, collections
rows=[json.loads(l) for l in open('/root/harpll_cot_env/out_v5_extra/diag_mn640.jsonl')]
print('n',len(rows))
for seed in sorted({r['seed'] for r in rows}):
    rs=[r for r in rows if r['seed']==seed]
    print('seed',seed,'n',len(rs),'ok',sum(r['ok'] for r in rs),
          'hit_max',sum(r['hit_max'] for r in rs),
          'has_ans',sum(r['has_ans'] for r in rs))
    for lo,hi in [(15,16),(17,18),(19,21),(22,30)]:
        b=[r for r in rs if lo<=r['gold_len']<=hi]
        print('  len',lo,'-',hi,'n',len(b),'ok',sum(r['ok'] for r in b),
              'hitmax',sum(r['hit_max'] for r in b),
              'hasans',sum(r['has_ans'] for r in b))
    print('  tpl',collections.Counter(r['template_id'] for r in rs if r['ok']))
