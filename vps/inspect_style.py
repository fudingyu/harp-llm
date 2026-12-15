import json
rs=[json.loads(l) for l in open('data/pilot_v5/samples.jsonl')]
st=[r for r in rs if r['split_role']=='ood_style' and r['family']=='T1'][:2]
for r in st:
    print(r['sample_id'], 'style=', r.get('style'))
    print('NL:', r['views']['nl'][:220].replace('\n',' | '))
    print('ANS:', r['answer'])
    print('traj_len:', len(r.get('trajectory',[]) or []))
    print('---')
