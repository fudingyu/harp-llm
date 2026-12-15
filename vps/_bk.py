import json,glob,os
for f in sorted(glob.glob('out_k/*t3*.json')):
    try: d=json.load(open(f,encoding='utf-8'))
    except Exception as e:
        print(f,'ERR',e); continue
    rows=d.get('rows',[])
    if not rows: continue
    print(os.path.basename(f), {r['split']:r.get('success') for r in rows})
print('--- out_k/best tree ---')
for root,dirs,files in os.walk('out_k/best'):
    for fn in files:
        p=os.path.join(root,fn)
        print(p, os.path.getsize(p))
