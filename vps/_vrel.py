import sys
sys.path.insert(0,'/root/harpll_cot_env')
from harpll.t1_value import load_tok
from harpll.o1_cot import build_rows
tok=load_tok()
for rel in (False, True):
    r=build_rows('data/mix_M50',tok,'train',fmt='cot',seed=1,rel=rel,ctx=2048)
    L=[len(x[0]) for x in r]
    L.sort()
    print('rel=%s rows=%d len med=%d max=%d'%(rel,len(r),L[len(L)//2],L[-1]))
    print('  tail:',repr(tok.decode(r[0][0][-50:])))
