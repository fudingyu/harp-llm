# -*- coding: utf-8 -*-
import json
import torch
from transformers import AutoTokenizer
from harpll.o1_gate2 import HF_DIR
from harpll.o1_cot import _mk_prompt
from harpll.passk import load_model
from harpll.s0_diag import bfs_dist, parse_t1, sample_problem_temp, decode, verify_fixed, verify_text

sid = 'T1-00075'
recs = [json.loads(l) for l in open('data/pilot_v8/samples.jsonl', encoding='utf-8')]
r = [x for x in recs if x['sample_id'] == sid][0]
tok = AutoTokenizer.from_pretrained(HF_DIR)
eos = tok.eos_token_id
m = load_model('v8', 16, 'cuda', 20261113)
dist, topt = bfs_dist(r['params'])
prompt = _mk_prompt(r, 'cot')
gens = sample_problem_temp(m, tok, prompt, 6, 640, 'cuda', 6, 777, 1.0)
for i, ids in enumerate(gens):
    g = decode(tok, ids, eos)
    ok, mark, na = verify_fixed(r, g)
    n, bad, pref, why = parse_t1(g, r['params'], dist, topt)
    print(f'--- sample {i} verify={ok} mark={mark} na={na} bad={bad} pref={pref}/{topt} why={why}')
    print('TAIL:', g[-260:].replace('\n', ' | '))
