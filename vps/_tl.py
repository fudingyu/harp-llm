import json,os
p='/root/harpll_cot_env/out_long/L1/train_log.json'
if not os.path.exists(p):
    print('train_log.json not yet')
else:
    d=json.load(open(p))
    print('entries',len(d))
    for e in d: print(' ep',e['ep'],'loss',e.get('loss_tail'),'probe',e.get('probe'))
