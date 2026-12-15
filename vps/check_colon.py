# -*- coding: utf-8 -*-
import json
from harpll import pilot

d = json.load(open('out_s0/smoke2_T1.0.json'))
recs = {json.loads(l)['sample_id']: json.loads(l)
        for l in open('data/pilot_v8/samples.jsonl', encoding='utf-8')}
p = d['problems'][0]
r = recs[p['sample_id']]
t = p['greedy_text']
i = t.rfind('答案')
u = t[i + 2:]
print('tail', [hex(ord(c)) for c in u[:4]])
for name, s in [('old', u.lstrip(': ')), ('new', u.lstrip(': ：'))]:
    c = pilot.parse_answer('T1', s)
    print(name, 'n', len(c), 'ok', pilot.verify_answer(r, c))
