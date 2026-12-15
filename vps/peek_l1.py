# -*- coding: utf-8 -*-
"""快速看 L1 某个 epoch 的三带读数(不干扰训练)。"""
import json, os, sys
sys.path.insert(0, '/root/harpll_cot_env')
import torch
from transformers import AutoModelForCausalLM
from harpll.o1_gate2 import inject_lora, HF_DIR, lora_rank, lora_alpha
from harpll.t1_value import load_tok, _a_ids
from harpll.train_t3_grpo import eval_greedy

ep = int(sys.argv[1]) if len(sys.argv) > 1 else 4
root = 'out_long/L1'
ck = f'{root}/seed20261113/F0/F0_lora_ep{ep}.pt'
if not os.path.exists(ck):
    print('no ckpt', ck); raise SystemExit(1)
m = AutoModelForCausalLM.from_pretrained(HF_DIR, dtype=torch.bfloat16)
m.eval()
inject_lora(m, r=lora_rank(), alpha=lora_alpha())
sd = torch.load(ck, map_location='cpu')
msd = dict(m.named_parameters()); hit = 0
with torch.no_grad():
    for k, v in sd.items():
        if k in msd:
            msd[k].copy_(v.to(msd[k].dtype)); hit += 1
m = m.to('cuda')
print(f'[peek] ep{ep} loaded {hit}/{len(sd)}', flush=True)
tok = load_tok(); aid = _a_ids(tok)
for split, data in [('ood_len','data/pilot_v8'),('ood_len2','data/ood_len2'),
                    ('ood_len3','data/ood_len3')]:
    recs=[json.loads(l) for l in open(data+'/samples.jsonl',encoding='utf-8')]
    pool=[r for r in recs if r['split_role']==split and r['family']=='T1']
    ev = eval_greedy(m, tok, aid, pool, 'cuda')
    print(f'[peek] ep{ep} {split}: {ev["success"]:.2f} ({ev["n_ok"]}/{ev["n"]})', flush=True)
