import json, os
print("%-8s %8s %8s %8s" % ("arm","in-band","mid","deep"))
for tag,f in [("base","out_v8/t3.json"),("A","out_s3/A_t3.json"),("B","out_s3/B_t3.json")]:
    if not os.path.exists(f):
        print(tag,"missing",f); continue
    d=json.load(open(f,encoding='utf-8'))
    rows={r['split']:r for r in d['rows']}
    print("%-8s %8.2f %8.2f %8.2f" % (tag,
        rows['ood_len']['success'], rows['ood_len2']['success'], rows['ood_len3']['success']))
print()
for tag,f in [("A","out_s3/A_derail.json"),("B","out_s3/B_derail.json")]:
    if not os.path.exists(f): continue
    d=json.load(open(f,encoding='utf-8')); s=d['summary']; o=s['onpath']
    ca=o['onpath_forced_conflict_any']; na=o['onpath_forced_nonconflict']
    print("%s derail: succ=%.2f conf_n=%d conf_acc=%s non_acc=%s" % (
        tag, s['success'], ca['n'], ca['acc'], na['acc']))
