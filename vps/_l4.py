import json,os
p='/root/harpll_cot_env/data/ood_len4/samples.jsonl'
if not os.path.exists(p):
    print('missing'); raise SystemExit
r=[json.loads(l) for l in open(p,encoding='utf-8')]
L=sorted(x['complexity']['path_len'] for x in r)
h=sorted(x['params']['h'] for x in r)
print('n=%d topt min=%d med=%d max=%d'%(len(r),L[0],L[len(L)//2],L[-1]))
print('grid_h min=%d med=%d max=%d'%(h[0],h[len(h)//2],h[-1]))
print('splits:',set(x['split_role'] for x in r))
