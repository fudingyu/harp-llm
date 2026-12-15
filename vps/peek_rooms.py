import json, sys, collections
sys.path.insert(0,'/root/harpll_cot_env')
import torch
from transformers import AutoModelForCausalLM
from harpll.o1_gate2 import inject_lora, HF_DIR, lora_rank, lora_alpha
from harpll.t1_value import load_tok, _a_ids
from harpll.train_t3_grpo import eval_greedy

root=sys.argv[1]; ep=int(sys.argv[2])
ck=f'{root}/seed20261113/F0/F0_lora_ep{ep}.pt'
m=AutoModelForCausalLM.from_pretrained(HF_DIR,dtype=torch.bfloat16); m.eval()
inject_lora(m,r=lora_rank(),alpha=lora_alpha())
sd=torch.load(ck,map_location='cpu'); msd=dict(m.named_parameters())
with torch.no_grad():
    for k,v in sd.items():
        if k in msd: msd[k].copy_(v.to(msd[k].dtype))
m=m.to('cuda')
tok=load_tok(); aid=_a_ids(tok)
recs=[json.loads(l) for l in open('/root/harpll_cot_env/data/ood_len3/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r['split_role']=='ood_len3' and r['family']=='T1']
ev=eval_greedy(m,tok,aid,pool,'cuda')
print(f'[peek] {root} ep{ep} ood_len3 ALL: {ev["success"]:.2f} ({ev["n_ok"]}/{ev["n"]})',flush=True)
# 按模板
agg=collections.defaultdict(lambda:[0,0])
for i,r in enumerate(pool):
    t=r['struct_id']['template_id']
    agg[t][0]+= ev.get('per_problem',[{}]*len(pool))[i].get('ok',0) if 'per_problem' in ev else 0
    agg[t][1]+=1
if 'per_problem' in ev:
    for t in sorted(agg):
        ok,n=agg[t]; print(f'  {t}: {ok}/{n} = {ok/n:.2f}')
else:
    print('  (eval_greedy 未返回 per_problem,需单独算)')
