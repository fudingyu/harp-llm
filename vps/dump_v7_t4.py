import json, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from harpll.o1_gate2 import inject_lora, HF_DIR
from harpll.o1_cot import gen_texts, STEPS_MARK
from harpll import pilot as cpu_pilot
device='cuda'
tok=AutoTokenizer.from_pretrained(HF_DIR)
m=AutoModelForCausalLM.from_pretrained(HF_DIR,dtype=torch.bfloat16); m.eval(); inject_lora(m)
sd=torch.load('/root/harpll_cot_env/out_v7/seed20261113/F0/F0_lora.pt',map_location='cpu')
msd=dict(m.named_parameters())
with torch.no_grad():
    for k,v in sd.items():
        if k in msd: msd[k].copy_(v.to(msd[k].dtype))
m=m.to(device)
recs=[json.loads(l) for l in open('/root/harpll_cot_env/data/pilot_v7/samples.jsonl',encoding='utf-8')]
pool=[r for r in recs if r['split_role']=='ood_comp' and r['family']=='T4']
ids=gen_texts(m,tok,pool,220,device,fmt='cot',greedy_batch=16)
eos=tok.eos_token_id
rows=[]
for r,g in zip(pool,ids):
    gen=tok.decode([t for t in g if t!=eos]).split('<|endoftext|>')[0]
    ans=gen.split('答案')[-1].lstrip('：: ')
    ok=cpu_pilot.verify_answer(r,cpu_pilot.parse_answer(r['family'],ans))
    rows.append({'sample_id':r['sample_id'],'template_id':r['template_id'],'ok':bool(ok),'gen':gen})
with open('/root/harpll_cot_env/v7_s13_t4_ood.jsonl','w',encoding='utf-8') as f:
    for x in rows: f.write(json.dumps(x,ensure_ascii=False)+'\n')
print('T4 ood ok',sum(x['ok'] for x in rows),'/',len(rows))
for x in rows[:6]:
    print('==',x['sample_id'],x['template_id'],'ok',x['ok'])
    print(x['gen'][:500])
