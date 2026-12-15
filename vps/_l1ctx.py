# -*- coding: utf-8 -*-
import json, sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import load_tok
from harpll.o1_cot import build_rows
tok=load_tok()
for d in ['data/long_train','data/pilot_v8']:
    rows=build_rows(d,tok,'train',fmt='cot',seed=1)
    L=[len(r[0]) for r in rows]
    L.sort()
    at_cap=sum(1 for x in L if x>=640)
    print('%-18s n=%d len min=%d med=%d max=%d ; >=640 的 %d (%.1f%%)'%(
        d,len(L),L[0],L[len(L)//2],L[-1],at_cap,100.0*at_cap/len(L)))
