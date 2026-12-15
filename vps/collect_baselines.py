import json
for s in ['20261113','20261114','20261115']:
    b=json.load(open(f'out_v5/seed{s}/F0/eval.json'))['eval']
    cf=b['counterfactual']['per_family']['T1']
    e=json.load(open('out_v5_extra/extra_evals.json'))[s]
    l6=json.load(open('out_v5_extra/extra_len640.json'))[s]
    print(s,'cf',cf,'style',e['ood_style']['per_family']['T1'],
          'len320',e['ood_len']['per_family']['T1'],
          'len640',l6['ood_len']['per_family']['T1'])
