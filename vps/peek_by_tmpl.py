import json, sys, collections
sys.path.insert(0,'/root/harpll_cot_env')
import torch
from transformers import AutoModelForCausalLM
from harpll.o1_gate2 import inject_lora, HF_DIR, lora_rank, lora_alpha
from harpll.t1_value import load_tok, _a_ids, T1Env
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

# 逐模板评测:把 pool 按模板切,各自跑 eval_greedy
recs=[json.loads(l) for l in open('/root/harpll_cot_env/data/ood_len3/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r['split_role']=='ood_len3' and r['family']=='T1']
by=collections.defaultdict(list)
for r in pool: by[r['struct_id']['template_id']].append(r)
tot_ok=0; tot_n=0
for t in sorted(by):
    ev=eval_greedy(m,tok,aid,by[t],'cuda')
    tot_ok+=ev['n_ok']; tot_n+=ev['n']
    print(f'[peek] {root} ep{ep} {t}: {ev["success"]:.2f} ({ev["n_ok"]}/{ev["n"]})',flush=True)
print(f'[peek] {root} ep{ep} ALL: {tot_ok}/{tot_n} = {tot_ok/tot_n:.2f}',flush=True)
