# 小规模验证:5 题,gate-rollout vs 自由生成
import json, sys, os
sys.path.insert(0,'.')
import torch
from harpll.t1_value import (load_model, load_tok, _a_ids, run_gate_rollout,
                             run_filter, eval_actions)

root='out_s3/_m50root'
os.makedirs(f'{root}/seed20261113/F0', exist_ok=True)
import shutil
shutil.copy('out_s3/M50_F0_lora.pt', f'{root}/seed20261113/F0/F0_lora.pt')

tok=load_tok(); aid=_a_ids(tok)
m=load_model(root, 20261113, 'F0', 'cpu')
print('[probe] model loaded', flush=True)
recs=[json.loads(l) for l in open('data/pilot_v8/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r['split_role']=='ood_len' and r['family']=='T1'][:5]
for name,fn in [('自由', run_filter), ('gate-rollout', run_gate_rollout)]:
    ok=0
    for r in pool:
        acts=fn(m,tok,r,'cpu',aid,max_steps=80)
        o,_=eval_actions(r,acts)
        ok+=int(o)
    print(f'[probe] {name}: {ok}/{len(pool)}', flush=True)
