import json
d=json.load(open('/root/harpll_cot_env/out_mix/M50_t3.json',encoding='utf-8'))
for r in d['rows']:
    print('%-10s succ=%.2f (%d/%d)'%(r['split'],r['success'],r['n_ok'],r['n']))
